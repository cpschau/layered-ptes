# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

"""
Sector configuration.

See docs in https://pypsa-eur.readthedocs.io/en/latest/configuration.html#sector
"""

from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from scripts.definitions.heat_source import HeatSource
from scripts.definitions.heat_system_type import HeatSystemType
from scripts.lib.validation.config._base import ConfigModel


class _SubnodesConfig(BaseModel):
    """Configuration for `sector.district_heating.subnodes` settings."""

    enable: bool = Field(
        False,
        description="Enable subnodes in district heating sector.",
    )
    n_subnodes: int = Field(
        10,
        description="Number of largest district heating subnodes that are explicitly represented in the network.",
    )
    demand_share: float | None = Field(
        None,
        description=(
            "Cumulative district heating demand share to represent explicitly. "
            "Values in [0, 1] are interpreted as fractions; values in (1, 100] "
            "are interpreted as percentages. Takes precedence over `n_subnodes` "
            "when set. The dh_subnodes resources are shared across planning "
            "horizons, so with several horizons the selection is made once "
            "against the final planning horizon and the resulting set of "
            "explicit systems is used by all of them."
        ),
    )
    countries: list[str] = Field(
        [],
        description="List of country codes to consider for district heating subnodes. If empty, all countries are considered.",
    )
    demand_column: str = Field(
        "Dem_GWh",
        description="Name of the column in the single-system level data to use for subnodes.",
    )
    label_column: str = Field(
        "Label",
        description="Name of the column in the single-system level data to use for subnode labels.",
    )
    demand_allocation: Literal[
        "base_region_capped",
        "country_capped",
        "uncapped",
        "isi_scaled",
    ] = Field(
        "base_region_capped",
        description=(
            "How explicit district-heating system demands are reconciled with "
            "the model demand: cap within each base region, cap and rebalance "
            "within each country, retain uncapped system demands, or scale "
            "using the ISI national assumptions."
        ),
    )
    use_isi_data_assumptions: bool | None = Field(
        None,
        deprecated="Use demand_allocation='isi_scaled' instead.",
        description=(
            "Deprecated compatibility flag. True selects 'isi_scaled' and "
            "takes precedence over demand_allocation."
        ),
    )
    census_areas: dict[str, Any] = Field(
        default_factory=lambda: {
            "enable": False,
            "data_file": "",
            "min_district_heating_share": 0.01,
            "processing": {
                "min_area": [10000, 100000, 0, 1000000],
                "buffer_factor": [0.01, 0.05, 0.05, 0],
                "buffer_absolute": 0,
            },
        },
        description="Optional census-based refinement of explicit district-heating subnode geometries.",
    )

    @model_validator(mode="before")
    @classmethod
    def resolve_legacy_isi_flag(cls, data: Any) -> Any:
        """Let the deprecated ISI flag override the allocation mode."""
        if isinstance(data, dict) and data.get("use_isi_data_assumptions") is True:
            data = data.copy()
            data["demand_allocation"] = "isi_scaled"
        return data

    @field_validator("demand_share")
    @classmethod
    def validate_demand_share(cls, v: float | None) -> float | None:
        """Accept cumulative DH demand shares as fractions or percentages."""
        if v is None:
            return v
        if v < 0 or v > 100:
            raise ValueError(
                "demand_share must lie in [0, 1] as a fraction or in (1, 100] as a percentage"
            )
        return v


class _PtesLayeredConfig(BaseModel):
    """Configuration for `sector.district_heating.ptes.layered` settings."""

    model_config = ConfigDict(allow_inf_nan=False)

    enable: bool = Field(
        False,
        description="Gate the per-layer heat-source COP expansion in "
        "`build_heat_source_profiles`. The layered volume model itself is "
        "selected by the number of layer_temperatures (>= 3).",
    )
    layer_temperatures: list[float] | Literal["auto"] = Field(
        default_factory=lambda: [90.0],
        description="Fixed layer temperatures in °C, hottest first, OR 'auto' to "
        "derive them per planning horizon from the network return temperature "
        "([top, ..., return, ..., bottom] centred on the mean return, with "
        "num_layers layers). One value keeps the simple "
        "energy-only model; three or more (or an automatic setting) select the "
        "layered volume model.",
    )
    num_layers: int = Field(
        5,
        description="Number of layers built when layer_temperatures is "
        "'auto' (odd, between 3 and 9).",
    )

    @field_validator("layer_temperatures")
    @classmethod
    def validate_layer_temperatures(cls, v: list[float] | str) -> list[float] | str:
        if isinstance(v, str):
            return v
        if not v:
            raise ValueError("layer_temperatures must not be empty")
        if len(v) > 10:
            raise ValueError(
                "at most 10 layer_temperatures are supported "
                "(HeatSource defines layers 'ptes layer 0' .. 'ptes layer 9')"
            )
        if any(a <= b for a, b in zip(v, v[1:])):
            raise ValueError(
                "layer_temperatures must be strictly decreasing (hottest first)"
            )
        return v

    @field_validator("num_layers")
    @classmethod
    def validate_num_layers(cls, v: int) -> int:
        if v < 3 or v > 9 or v % 2 == 0:
            raise ValueError(
                "num_layers must be an odd integer between 3 and 9 (used only "
                "when layer_temperatures is 'auto')"
            )
        return v

    @property
    def effective_num_layers(self) -> int:
        """Layer count implied by the config (num_layers when derived)."""
        if isinstance(self.layer_temperatures, str):
            return self.num_layers
        return len(self.layer_temperatures)


class _PtesConfig(BaseModel):
    """
    Configuration for `sector.district_heating.ptes` settings.

    Pit thermal energy storage [PTES] settings. PTES is used only in district heating.
    See `prepare_sector_network <https://pypsa-eur.readthedocs.io/en/latest/sector.html#module-prepare_sector_network>`_
    and `build_ptes_operations <https://pypsa-eur.readthedocs.io/en/latest/sector.html#module-build_ptes_operations>`_.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    enable: bool = Field(
        True,
        description="Enable PTES. The function `add_heat()` in `prepare_sector_network` then adds the stores "
        "`<node> urban central water pits` as well as the links `<node> urban central water pits charger` "
        "and `<node> urban central water pits discharger`. Important note: PTES discharge must be boosted when its top temperature is below the network forward temperature. This requires adding PTES as a heat source in urban central heating.",
    )
    temperature_dependent_capacity: bool = Field(
        False,
        description="If True, the energy-only store capacity is scaled by the "
        "operating vs design temperature spread: "
        "e_max_pu = (top_temperature - bottom_temperature) / "
        "(design_top_temperature - design_bottom_temperature), a time-varying "
        "profile with dynamic ('forward'/'return') temperatures. If False, "
        "e_max_pu = 1 (capacity independent of network "
        "temperatures). Discharge boosting is governed by `discharge_boosting`, "
        "not by this setting. The layered volume model ignores this setting.",
    )
    discharge_boosting: bool = Field(
        True,
        description="If True, the simple store boosts discharge whenever the "
        "network forward temperature exceeds its top temperature, via a booster "
        "heat pump or the resistive route. If False, the store is "
        "temperature-blind on discharge and delivers its top temperature into "
        "the network regardless -- the deliberately naive representation. Only "
        "defined for the simple model (`layered.enable: false`) with a constant "
        "`top_temperature` and `discharge_resistive_boosting: false`.",
    )
    dynamic_capacity: bool = Field(
        False,
        description="Preserve an already time-varying e_max_pu profile when "
        "copying PTES vintages between myopic planning horizons in "
        "`add_brownfield`; this option does not itself make capacity dynamic. Requires "
        "temperature_dependent_capacity and dynamic ('forward'/'return') "
        "top/bottom temperatures, where the capacity scaling follows the "
        "district heating network temperatures.",
    )
    discharge_resistive_boosting: bool = Field(
        False,
        description="If True, discharge boosting uses the dual-use resistive heater "
        "instead of booster heat pumps. Requires sector.resistive_heaters. "
        "`prepare_sector_network` then routes the heater output through a "
        "resistive-heat bus with two routing links (stand-alone DH supply and "
        "`<node> urban central water pits resistive booster`); the dischargers "
        "inject their boost energy demand b * p_discharge, with "
        "b = (T_forward - T_layer) / (T_layer - T_return), onto a per-node "
        "boost-demand bus that the booster must serve. The boost terms are "
        "pre-computed in `build_ptes_operations`.",
    )
    top_temperature_charging: bool = Field(
        False,
        description="Allow the paid urban-central air heat pump and resistive "
        "heater to operate in an alternative mode that supplies the fixed "
        "top-temperature charging bus of layered PTES. Ordinary district-heat "
        "charging remains limited to layers no hotter than the forward "
        "temperature. Requires layered.enable and at least three PTES layers.",
    )
    top_charging_booster: bool = Field(
        False,
        description="Must stay false. Lifting discharged volume onto the shared "
        "top-temperature charging bus would let the free network route ride on "
        "booster heat, so true is rejected.",
    )
    top_temperature: float | Literal["forward"] = Field(
        90.0,
        description="Simple-model operating hot-side PTES temperature in °C, not a layered-model state. When it falls below the nodal forward "
        "temperature, additional heating (boosting) is needed during discharge following a similar logic as "
        "for other heat sources. If set to 'forward', the operating temperature follows the forward profile "
        "dynamically, capped at `design_top_temperature`; boosting therefore remains active where the "
        "forward temperature exceeds that design cap.",
    )
    bottom_temperature: float | Literal["return"] = Field(
        35.0,
        description="Simple-model operating cold-side PTES reference temperature in °C, not a layered-model state. It can be set to 'return' to follow the return "
        "temperature profile dynamically. In a temperature-dependent simple model this limits usable capacity "
        "to the above-return band, but does not itself disable boosting. In remaining boost hours the heat-pump "
        "variant still cools its source by `booster_source_dt`, whereas resistive boosting has no evaporator. "
        "A direct-only setup also requires the top temperature to cover the full forward-temperature profile.",
    )
    design_top_temperature: float = Field(
        90,
        gt=0,
        description="Reference hot-side temperature in °C used with design_bottom_temperature to express physical pit volume as nominal e_nom and normalize CAPEX/potential when temperature-dependent capacity or dynamic top/bottom specifications are used. A static numeric simple model with temperature_dependent_capacity disabled uses its operating spread instead. This setting also caps top_temperature='forward'.",
    )
    design_bottom_temperature: float = Field(
        35,
        gt=0,
        description="Reference cold-side temperature in °C used with design_top_temperature to express physical pit volume as nominal e_nom and normalize CAPEX/potential when temperature-dependent capacity or dynamic top/bottom specifications are used. A static numeric simple model with temperature_dependent_capacity disabled uses its operating spread instead. This setting does not clip bottom_temperature='return'.",
    )
    booster_source_dt: float = Field(
        6,
        gt=0,
        description="Source-side temperature drop ΔT in K of the PTES booster heat pump: how far "
        "below the HP inlet the discharged volume is cooled across the evaporator. "
        "Sets the COP source-outlet and the deposit-layer target. See `build_ptes_operations`.",
    )
    booster_min_lift: bool = Field(
        False,
        description="Size the PTES booster heat pump by the lift it must "
        "supply. Layered model: a layer above the return layer is preheated by "
        "the direct heat exchanger, so the booster only lifts the network water "
        "from the layer to the forward temperature: the discharger routes the "
        "volume share phi = q_c (COP - 1) / (COP E_hp), with q_c = rho c_p "
        "(T_forward - T_layer), through the booster evaporator and returns the "
        "rest to the return layer. phi > 1 fails the build on the nodes of "
        "subnodes.countries; elsewhere those steps keep the full-flow rule with a "
        "warning. Simple model: the booster lifts the direct heat from the top to "
        "the forward temperature, so the discharger delivers the share phi = 1 / "
        "(1 + alpha (COP - 1) / COP) of the store debit directly, with alpha = "
        "(T_forward - T_top) / (T_top - T_return), and sends 1 - phi to the "
        "booster evaporator. If False, every boosted cubic metre of the layered "
        "model passes the evaporator and the simple model splits its debit by "
        "booster_source_dt. Requires booster heat "
        "pumps that boost the discharge (discharge_resistive_boosting: false, "
        "discharge_boosting: true).",
    )
    booster_shared_capacity: bool = Field(
        False,
        description="Share the invested capacity of the layered-PTES booster "
        "heat pump between its source layers in every time step: the summed "
        "booster heat of all per-layer boosters must not exceed the invested "
        "capacity in each snapshot, and each per-layer booster may use all of "
        "it. If False, the invested capacity is split between the source layers "
        "once for all snapshots (sum of the per-layer capacities <= invested "
        "capacity). Requires the layered model "
        "(>= 3 layer_temperatures) with booster heat pumps "
        "(discharge_resistive_boosting: false).",
    )
    booster_capital_cost: float | None = Field(
        None,
        ge=0,
        description="Optional annualized PTES booster heat-pump cost in EUR/MW_th/a. "
        "When unset, the cost database value for the PTES heat-source type is used. "
        "This applies only to the PTES capacity-carrying booster link and does not "
        "change other heat pumps that share its cost-database technology.",
    )
    standing_loss_per_hour: float | None = Field(
        None,
        ge=0,
        description="Standing-loss rate of the paid PTES store as a fraction of "
        "stored energy per hour (e.g. 7.58e-5, the DEA catalogue decay rate). "
        "When unset, the cost database value `central water pit storage, "
        "standing_losses` / 100 is used.",
    )
    standing_loss_reference_temperature: float | None = Field(
        None,
        description="Temperature in °C above which stored PTES energy decays at "
        "the standing-loss rate (DEA catalogue: 34 degC). In the layered model "
        "the interlayer loss flux of layer l is weighted by "
        "max(T_l - T_ref, 0) / (T_l - T_coldest), so the summed loss is the rate "
        "applied to the energy above T_ref and layers at or below T_ref do not "
        "decay. A T_ref at or above the hottest layer is rejected. The simple "
        "model applies the rate to its entire booked energy; the key affects the "
        "layered model only. Unset keeps the uniform law: the rate applies to "
        "the energy above the coldest layer.",
    )
    layered: "_PtesLayeredConfig" = Field(
        default_factory=lambda: _PtesLayeredConfig(),
        description="Layered PTES volume model settings. The layered model is used when >= 3 "
        "layer_temperatures are given; fewer layers fall back to the simple energy-only model. "
        "The enable flag gates the per-layer heat-source COP expansion in `build_heat_source_profiles`.",
    )
    potential_limit: dict[str, Any] = Field(
        default_factory=lambda: {
            "enable": False,
            "explicit_subnodes": True,
            "remaining_regions": True,
            "osm_landcover_codes": [21, 23, 32, 33],
            "excluder_resolution": 10,
            "min_area": 10000,
            "unit_volume_m3": 70000,
            "land_take_factor": 2.0,
            "natura": True,
            "groundwater_depth": True,
            "max_groundwater_depth": -10,
            "groundwater_criterion": "surface",
            "pit_excavation_depth_m": 11.3,
        },
        description="Optional PTES storage-volume limits (m3) derived from eligible land within district-heating areas, each counted on a region of its own country; the energy ceiling is derived in add_ptes at the effective temperature spread. Connected patches of eligible land smaller than the ground plot of one pit, min_area * land_take_factor, are ignored. groundwater_criterion 'surface' keeps land whose water table lies deeper than max_groundwater_depth, 'pit_bottom' deeper than pit_excavation_depth_m + 13 m (Sifnaios et al. 2023).",
    )

    @field_validator("top_temperature")
    @classmethod
    def validate_top_temperature(cls, v):
        if isinstance(v, (int, float)) and v <= 0:
            raise ValueError("top_temperature must be > 0 when specified as a number")
        return v

    @field_validator("bottom_temperature")
    @classmethod
    def validate_bottom_temperature(cls, v):
        if isinstance(v, (int, float)) and v <= 0:
            raise ValueError(
                "bottom_temperature must be > 0 when specified as a number"
            )
        return v

    @model_validator(mode="after")
    def validate_temperature_order(self):
        top = self.top_temperature
        bottom = self.bottom_temperature
        if isinstance(top, (int, float)) and isinstance(bottom, (int, float)):
            if top <= bottom:
                raise ValueError(
                    f"top_temperature ({top}) must be > bottom_temperature ({bottom})"
                )
        if self.design_top_temperature <= self.design_bottom_temperature:
            raise ValueError(
                f"design_top_temperature ({self.design_top_temperature}) must be > "
                f"design_bottom_temperature ({self.design_bottom_temperature})"
            )
        return self

    @model_validator(mode="after")
    def validate_consistency(self):
        dynamic_temperatures = isinstance(self.top_temperature, str) or isinstance(
            self.bottom_temperature, str
        )
        if self.layered.enable and not self.enable:
            raise ValueError(
                "district_heating.ptes.layered.enable requires "
                "district_heating.ptes.enable"
            )
        if self.top_temperature_charging and not self.enable:
            raise ValueError(
                "district_heating.ptes.top_temperature_charging requires "
                "district_heating.ptes.enable"
            )
        if self.top_charging_booster:
            raise ValueError(
                "district_heating.ptes.top_charging_booster is retired: all pit "
                "representations share one top-temperature charging bus, on "
                "which the free network route could ride on booster heat "
                "(free = g * booster / (1 - g))."
            )
        if not self.discharge_boosting and (
            self.layered.enable
            or self.layered.effective_num_layers >= 3
            or self.discharge_resistive_boosting
            or isinstance(self.top_temperature, str)
        ):
            raise ValueError(
                "district_heating.ptes.discharge_boosting: false requires the "
                "simple model (layered disabled, < 3 layer_temperatures) with a "
                "constant top_temperature and discharge_resistive_boosting: "
                "false; the layered model boosts per layer and a dynamic top "
                "follows the network by construction"
            )
        if self.booster_min_lift and (
            self.discharge_resistive_boosting or not self.discharge_boosting
        ):
            raise ValueError(
                "district_heating.ptes.booster_min_lift requires booster heat "
                "pumps that boost the discharge (discharge_resistive_boosting: "
                "false, discharge_boosting: true); the resistive boost and a "
                "temperature-blind store have no booster to size"
            )
        if self.booster_shared_capacity and (
            self.layered.effective_num_layers < 3 or self.discharge_resistive_boosting
        ):
            raise ValueError(
                "district_heating.ptes.booster_shared_capacity requires the "
                "layered model (>= 3 layer_temperatures) with booster heat pumps "
                "(discharge_resistive_boosting: false); only it has per-layer "
                "boosters that share one invested capacity"
            )
        if self.layered.effective_num_layers >= 3 and dynamic_temperatures:
            raise ValueError(
                "dynamic top/bottom temperatures ('forward'/'return') are not "
                "supported by the layered volume model (>= 3 layer_temperatures); "
                "layer temperatures are fixed constants"
            )
        if self.dynamic_capacity and not (
            dynamic_temperatures and self.temperature_dependent_capacity
        ):
            raise ValueError(
                "district_heating.ptes.dynamic_capacity requires "
                "temperature_dependent_capacity and dynamic top/bottom "
                "temperatures ('forward'/'return'); otherwise the capacity "
                "scaling is static"
            )
        return self


class _DistrictHeatingConfig(ConfigModel):
    """Configuration for `sector.district_heating` settings."""

    potential: float | dict[str, float] = Field(
        0.6,
        description="Maximum fraction of urban demand which can be supplied by district heating. If given as dictionary, specify one value per country modeled or provide a default value with key `default` to fill values for all unspecified countries.",
    )
    progress: dict[int, float] = Field(
        default_factory=lambda: {
            2020: 0.0,
            2025: 0.1,
            2030: 0.25,
            2035: 0.4,
            2040: 0.55,
            2045: 0.75,
            2050: 1.0,
        },
        description="Increase of today's district heating demand to potential maximum district heating share. Progress = 0 means today's district heating share. Progress = 1 means maximum fraction of urban demand is supplied by district heating.",
    )
    district_heating_loss: float = Field(
        0.15,
        description="Share increase in district heat demand in urban central due to heat losses.",
    )
    supply_temperature_approximation: dict[str, Any] = Field(
        default_factory=lambda: {
            "max_forward_temperature_baseyear": {
                "FR": 110,
                "DK": 75,
                "DE": 109,
                "CZ": 130,
                "FI": 115,
                "PL": 130,
                "SE": 102,
                "IT": 90,
            },
            "min_forward_temperature_baseyear": {"DE": 82},
            "return_temperature_baseyear": {"DE": 58},
            "lower_threshold_ambient_temperature": 0,
            "upper_threshold_ambient_temperature": 10,
            "rolling_window_ambient_temperature": 72,
            "relative_annual_temperature_reduction": 0.01,
        },
        description="Supply temperature approximation settings.",
    )
    ptes: _PtesConfig = Field(
        default_factory=_PtesConfig,
        description="Pit thermal energy storage (PTES) settings.",
    )
    heat_source_cooling: float | dict[str, float] = Field(
        6.0,
        description="Typical source-side cooling dT [K] applied by the heat "
        "pump: either a flat scalar for all sources or a per-source mapping "
        "with a required 'default' entry covering unlisted sources (PTES "
        "layer sources fall back to a 'ptes' entry before the default). With "
        "heat_pump_cooling_iterative this value seeds the iterative solve for "
        "preheating central sources.",
    )
    heat_pump_cooling_iterative: bool = Field(
        False,
        description="Optional alternative to the fixed typical cooling: solve "
        "the source-side cooling and the COP consistently for preheating "
        "central heat sources via fixed-point (Picard) iteration of "
        "dT_cool = (COP - 1)/COP * (T_forward - T_source), seeded from the "
        "typical heat_source_cooling value.",
    )
    heat_source_boosting_by_lift: bool = Field(
        False,
        description="Size the heat-pump share of urban-central heat sources "
        "between return and forward temperature by the lift. The preheater "
        "heats an equal flow of network water to T_source, so the heat pump "
        "lifts it to T_forward and its evaporator needs E = (T_forward - "
        "T_source)(1 - 1/COP) per unit of network water: the boosting share is "
        "b = E / (T_source - T_return + E) and the heat pump delivers exactly "
        "the share (T_forward - T_source)/(T_forward - T_return) of the "
        "district heat. Applies to geothermal and PtX waste heat; PTES "
        "keeps its own routing. The COP and heat_source_cooling are unchanged. "
        "With heat_pump_cooling_iterative the iterated cooling equals E, so "
        "geothermal keeps its iterative share and PtX waste heat "
        "gets the lift-sized share. If False, b = heat_source_cooling / "
        "(T_source - T_return + heat_source_cooling), independent of the "
        "forward temperature.",
    )
    heat_source_cooling_by_lift: bool = Field(
        False,
        description="Scale the geothermal potential in preheating hours "
        "(T_return < T_source <= T_forward) by the source cooling the "
        "lift-sized split extracts below the return, min(heat_source_cooling, "
        "(T_forward - T_source)(1 - 1/COP)), instead of the full "
        "heat_source_cooling, so the potential meets direct use at T_source = "
        "T_forward. Requires heat_source_boosting_by_lift. With "
        "heat_pump_cooling_iterative the iterated cooling already equals this "
        "value. If False, preheating hours count the full heat_source_cooling, "
        "also at T_source = T_forward where the source is used directly.",
    )

    @model_validator(mode="after")
    def validate_heat_source_cooling_by_lift(self):
        if self.heat_source_cooling_by_lift and not self.heat_source_boosting_by_lift:
            raise ValueError(
                "district_heating.heat_source_cooling_by_lift requires "
                "district_heating.heat_source_boosting_by_lift"
            )
        return self

    @field_validator("heat_source_cooling")
    @classmethod
    def validate_heat_source_cooling(cls, v):
        if isinstance(v, dict) and "default" not in v:
            raise ValueError(
                "heat_source_cooling given as a mapping requires a 'default' "
                "entry for unlisted heat sources"
            )
        return v

    log_heat_pump_cooling_iterations: bool = Field(
        False,
        description="Debugging aid: write the full per-node, per-timestep, "
        "per-iteration cooling/COP trace of the iterative solve to "
        "heat_pump_cooling_iterations_<...>.csv alongside the COP profiles.",
    )
    heat_pump_cop_approximation: dict[str, Any] = Field(
        default_factory=lambda: {
            "refrigerant": "ammonia",
            "heat_exchanger_pinch_point_temperature_difference": 5,
            "isentropic_compressor_efficiency": 0.8,
            "heat_loss": 0.0,
            "min_delta_t_lift": 10,
        },
        description="Heat pump COP approximation settings.",
    )
    dh_areas: dict[str, Any] = Field(
        default_factory=lambda: {"buffer": 1000, "handle_missing_countries": "fill"},
        description="District heating areas settings.",
    )
    ignore_missing_geothermal_data: bool = Field(
        False,
        description="If true, missing geothermal data for non-EU countries will be ignored. If false, an error will be raised if countries with missing data are modelled while geothermal heat is included as a heat source.",
    )
    restrict_geothermal_potential_to_dh_areas: bool = Field(
        False,
        description="If true, restrict the geothermal LAU potentials to the district-heating areas: assign each LAU's supply wholly to the DH area it overlaps most and every DH area to the region containing its representative point, instead of a binary LAU-region intersection. Drops LAU supply outside any DH area and removes the double-counting of LAUs straddling a subnode and its residual region.",
    )
    limit_potential_by_demand: bool = Field(
        False,
        description="If true, cap each district-heating area's heat-source potential by its annual generated heat Dem_GWh * (1 + district_heating_loss) before aggregating to the region (the utilisation potential of Manz et al. 2024). Applies to geothermal (implies the DH-area allocation) and river/lake water; for sea water (an unlimited source) it instead caps the sea heat pump at the coastal DH share of the node's peak DH load, so one coastal access point cannot supply an entire inland base region.",
    )

    heat_source_temperatures: dict[str, float] = Field(
        default_factory=lambda: {
            "geothermal": 65,
            "electrolysis_waste": 70,
            "fuel_cell_waste": 70,
            "fischer_tropsch_waste": 200,
            "haber_bosch_waste": 200,
            "sabatier_waste": 200,
            "methanolisation_waste": 200,
        },
        description=(
            "Assumed constant temperatures (°C) of heat sources used for "
            "district heating. When a heat source is included in `heat_sources`, "
            "its temperature determines whether heat can be used directly "
            "(T_source > T_forward), the ratio for preheating "
            "(T_return < T_source < T_forward), or boosting via heat pumps."
        ),
    )

    @field_validator("heat_source_temperatures")
    @classmethod
    def validate_heat_source_temperature_keys(
        cls, v: dict[str, float]
    ) -> dict[str, float]:
        """Ensure all keys are valid heat sources with config-defined temperatures."""
        valid_keys = {s.value for s in HeatSource if s.temperature_from_config}
        invalid = set(v.keys()) - valid_keys
        if invalid:
            raise ValueError(
                f"Invalid heat_source_temperatures key(s): {sorted(invalid)}. "
                f"Valid keys: {sorted(valid_keys)}"
            )
        return v

    fallback_ptx_heat_losses: float = Field(
        0.05,
        description=(
            "Assumed fractional heat loss for PtX processes whose technology data "
            "does not provide an explicit heat output efficiency (currently Sabatier "
            "and H2 Fuel Cell). For these processes the waste heat efficiency is "
            "calculated as ``1 - fallback_ptx_heat_losses - main_efficiency`` with `main_efficiency` referring to the `efficiency` field in the cost data. "
            "See ``HeatSource.get_waste_heat_efficiency()`` in "
            "``scripts/definitions/heat_source.py`` and ``add_waste_heat()`` in "
            "``scripts/prepare_sector_network.py``."
        ),
    )
    subnodes: _SubnodesConfig = Field(
        default_factory=_SubnodesConfig,
        description="Configuration options for explicit representation of largest district heating systems as subnodes.",
    )


class _ResidentialHeatDsmConfig(BaseModel):
    """Configuration for `sector.residential_heat.dsm` settings."""

    enable: bool = Field(
        False,
        description="Enable residential heat demand-side management that allows heating systems to provide flexibility by shifting demand within configurable time periods. Models building thermal mass as energy storage.",
    )
    direction: list[str] = Field(
        default_factory=lambda: ["overheat", "undercool"],
        description="'overheat-undercool' means both pre-heating and delayed heating are allowed. 'overheat' allows only pre-heating where buildings are heated up above target temperature and then allowed to cool down, while 'undercool' allows only delayed heating where buildings can cool below target temperature and then be heated up again.",
    )
    restriction_value: dict[int, float] = Field(
        default_factory=lambda: {
            2020: 0.06,
            2025: 0.16,
            2030: 0.27,
            2035: 0.36,
            2040: 0.38,
            2045: 0.39,
            2050: 0.4,
        },
        description="Maximum state of charge (as fraction) for heat flexibility storage representing available thermal buffer capacity in buildings. Set to 0 for no flexibility or to 1.0 to assume that the entire heating demand can contribute to flexibility.",
    )
    restriction_time: list[int] = Field(
        default_factory=lambda: [10, 22],
        description="Checkpoint hours (0-23) at which heat flexibility storage must return to baseline state of charge, i.e. the residence surplus or missing heat be balanced. Time is the local time for each country and bus. Default: [10, 22] creates 12-hour periods with checkpoints at 10am and 10pm.",
    )


class _ResidentialHeatConfig(BaseModel):
    """Configuration for `sector.residential_heat` settings."""

    dsm: _ResidentialHeatDsmConfig = Field(
        default_factory=_ResidentialHeatDsmConfig,
        description="Configuration options for residential heat demand-side management (DSM). See `smartEn DSM study <https://smarten.eu/wp-content/uploads/2022/09/SmartEn-DSF-benefits-2030-Report_DIGITAL.pdf>`_ (Appendix A) for methodology.",
    )


class _RetrofittingConfig(BaseModel):
    """Configuration for `sector.retrofitting` settings."""

    retro_endogen: bool = Field(
        False,
        description="Add retrofitting as an endogenous system which co-optimise space heat savings.",
    )
    cost_factor: float = Field(1.0, description="Weight costs for building renovation.")
    interest_rate: float = Field(
        0.04, description="The interest rate for investment in building components."
    )
    annualise_cost: bool = Field(
        True, description="Annualise the investment costs of retrofitting."
    )
    tax_weighting: bool = Field(
        False,
        description="Weight the costs of retrofitting depending on taxes in countries.",
    )
    construction_index: bool = Field(
        True,
        description="Weight the costs of retrofitting depending on labour/material costs per country.",
    )


class _OverdimensionHeatGeneratorsConfig(BaseModel):
    """
    Cost-only multipliers for central and decentral heat generators.

    They proxy the cost of peak capacity not represented by modeled heat-demand
    snapshots; they do not impose a capacity margin or change efficiency.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    decentral: float = Field(gt=0)
    central: float = Field(gt=0)


class _CHPConfig(BaseModel):
    """Configuration for `sector.chp` settings."""

    enable: bool = Field(
        True, description="Add option for using Combined Heat and Power (CHP)."
    )
    fuel: list[str] = Field(
        default_factory=lambda: ["solid biomass", "gas"],
        description='Possible options are all fuels which have an existing bus and their CO2 intensity is given in the technology data. Currently possible are "gas", "oil", "methanol", "lignite", "coal" as well as "solid biomass". For all fuels except solid biomass, the techno-economic data from gas CHP is used. For the special case of solid biomass fuel, both CHP plants with and without carbon capture are added.',
    )
    micro_chp: bool = Field(
        False,
        description="Add option for using gas-fired Combined Heat and Power (CHP) for decentral areas.",
    )


class _MethanolConfig(BaseModel):
    """Configuration for `sector.methanol` settings."""

    regional_methanol_demand: bool = Field(
        False,
        description="Spatially resolve methanol demand. Set to true if regional CO2 constraints needed.",
    )
    methanol_reforming: bool = Field(False, description="Add methanol reforming.")
    methanol_reforming_cc: bool = Field(
        False, description="Add methanol reforming with carbon capture."
    )
    methanol_to_kerosene: bool = Field(False, description="Add methanol to kerosene.")
    methanol_to_power: dict[str, bool] = Field(
        default_factory=lambda: {
            "ccgt": False,
            "ccgt_cc": False,
            "ocgt": True,
            "allam": False,
        },
        description="Add different methanol to power technologies.",
    )
    biomass_to_methanol: bool = Field(True, description="Add biomass to methanol.")
    biomass_to_methanol_cc: bool = Field(
        False, description="Add biomass to methanol with carbon capture."
    )


class _TransmissionEfficiencyConfig(BaseModel):
    """Configuration for `sector.transmission_efficiency` settings."""

    enable: list[str] = Field(
        default_factory=lambda: [
            "DC",
            "H2 pipeline",
            "gas pipeline",
            "electricity distribution grid",
        ],
        description="Switch to select the carriers for which transmission efficiency is to be added. Carriers not listed assume lossless transmission.",
    )
    DC: dict[str, float] = Field(
        default_factory=lambda: {
            "efficiency_static": 0.98,
            "efficiency_per_1000km": 0.977,
        },
        description="DC transmission efficiency.",
    )
    H2_pipeline: dict[str, float] = Field(
        default_factory=lambda: {
            "efficiency_per_1000km": 1,
            "compression_per_1000km": 0.018,
        },
        alias="H2 pipeline",
        description="H2 pipeline transmission efficiency.",
    )
    gas_pipeline: dict[str, float] = Field(
        default_factory=lambda: {
            "efficiency_per_1000km": 1,
            "compression_per_1000km": 0.01,
        },
        alias="gas pipeline",
        description="Gas pipeline transmission efficiency.",
    )
    electricity_distribution_grid: dict[str, float] = Field(
        default_factory=lambda: {"efficiency_static": 0.97},
        alias="electricity distribution grid",
        description="Electricity distribution grid efficiency.",
    )

    model_config = ConfigDict(populate_by_name=True)


class _LimitMaxGrowthConfig(BaseModel):
    """Configuration for `sector.limit_max_growth` settings."""

    enable: bool = Field(
        False, description="Add option to limit the maximum growth of a carrier."
    )
    factor: float = Field(
        1.3,
        description="The maximum growth factor of a carrier (e.g. 1.3 allows  30% larger than max historic growth).",
    )
    max_growth: dict[str, float] = Field(
        default_factory=lambda: {
            "onwind": 16,
            "solar": 28,
            "offwind-ac": 35,
            "offwind-dc": 35,
        },
        description="The historic maximum growth of a carrier.",
    )
    max_relative_growth: dict[str, float] = Field(
        default_factory=lambda: {
            "onwind": 3,
            "solar": 3,
            "offwind-ac": 3,
            "offwind-dc": 3,
        },
        description="The historic maximum relative growth of a carrier.",
    )


class _EnhancedGeothermalConfig(BaseModel):
    """Configuration for `sector.enhanced_geothermal` settings."""

    enable: bool = Field(
        False, description="Add option to include Enhanced Geothermal Systems."
    )
    flexible: bool = Field(
        True, description="Add option for flexible operation (see Ricks et al. 2024)."
    )
    max_hours: int = Field(
        240,
        description="The maximum hours the reservoir can be charged under flexible operation.",
    )
    max_boost: float = Field(
        0.25, description="The maximum boost in power output under flexible operation."
    )
    var_cf: bool = Field(
        True,
        description="Add option for variable capacity factor (see Ricks et al. 2024).",
    )
    sustainability_factor: float = Field(
        0.0025,
        description="Share of sourced heat that is replenished by the earth's core (see details in `build_egs_potentials.py <https://github.com/PyPSA/pypsa-eur-sec/blob/master/scripts/build_egs_potentials.py>`_).",
    )


class _SolidBiomassImportConfig(BaseModel):
    """Configuration for `sector.solid_biomass_import` settings."""

    enable: bool = Field(
        False, description="Add option to include solid biomass imports."
    )
    price: float = Field(
        54, description="Price for importing solid biomass (currency/MWh)."
    )
    max_amount: float = Field(
        1390, description="Maximum solid biomass import potential (TWh)."
    )
    upstream_emissions_factor: float = Field(
        0.1, description="Upstream emissions of solid biomass imports."
    )


class _ImportsConfig(BaseModel):
    """Configuration for `sector.imports` settings."""

    enable: bool = Field(
        False, description="Add option to include renewable energy imports."
    )
    limit: float = Field(
        float("inf"), description="Maximum allowed renewable energy imports (TWh)."
    )
    limit_sense: str = Field("<=", description="Sense of the limit.")
    price: dict[str, float] = Field(
        default_factory=lambda: {
            "H2": 74,
            "NH3": 97,
            "methanol": 121,
            "gas": 122,
            "oil": 125,
        },
        description="Price for importing renewable energy of carrier.",
    )


class SectorConfig(BaseModel):
    """Configuration for `sector` settings."""

    transport: bool = Field(True, description="Flag to include transport sector.")
    heating: bool = Field(True, description="Flag to include heating sector.")
    biomass: bool = Field(True, description="Flag to include biomass sector.")
    industry: bool = Field(True, description="Flag to include industry sector.")
    shipping: bool = Field(True, description="Flag to include shipping sector.")
    aviation: bool = Field(True, description="Flag to include aviation sector.")
    agriculture: bool = Field(True, description="Flag to include agriculture sector.")
    fossil_fuels: bool = Field(
        True, description="Flag to include imports of fossil fuels."
    )

    district_heating: _DistrictHeatingConfig = Field(
        default_factory=_DistrictHeatingConfig,
        description="District heating configuration.",
    )

    heat_sources: dict[HeatSystemType, list[HeatSource]] = Field(
        default_factory=lambda: {
            HeatSystemType.URBAN_CENTRAL: [
                HeatSource.AIR,
                HeatSource.PTES,
                HeatSource.GEOTHERMAL,
                HeatSource.ELECTROLYSIS_WASTE,
                HeatSource.FUEL_CELL_WASTE,
                HeatSource.FISCHER_TROPSCH_WASTE,
                HeatSource.HABER_BOSCH_WASTE,
                HeatSource.SABATIER_WASTE,
                HeatSource.METHANOLISATION_WASTE,
            ],
            HeatSystemType.URBAN_DECENTRAL: [HeatSource.AIR],
            HeatSystemType.RURAL: [HeatSource.AIR, HeatSource.GROUND],
        },
        description=(
            "Heat sources by heat system type. Allowed: "
            "urban central: all except 'ground'; "
            "urban decentral: ['air']; "
            "rural: ['air', 'ground']."
        ),
    )

    @field_validator("heat_sources")
    @classmethod
    def validate_heat_sources_for_system_type(
        cls, v: dict[HeatSystemType, list[HeatSource]]
    ) -> dict[HeatSystemType, list[HeatSource]]:
        """Validate that heat sources are appropriate for each system type."""
        allowed_heat_sources = {
            HeatSystemType.URBAN_CENTRAL: [
                s for s in HeatSource if s != HeatSource.GROUND
            ],
            HeatSystemType.URBAN_DECENTRAL: [HeatSource.AIR],
            HeatSystemType.RURAL: [HeatSource.AIR, HeatSource.GROUND],
        }
        for system_type, sources in v.items():
            allowed = allowed_heat_sources[system_type]
            invalid = [s for s in sources if s not in allowed]
            if invalid:
                raise ValueError(
                    f"Heat source(s) {[s.value for s in invalid]} not allowed for "
                    f"'{system_type.value}'. Allowed: {[s.value for s in allowed]}."
                )
        return v

    residential_heat: _ResidentialHeatConfig = Field(
        default_factory=_ResidentialHeatConfig,
        description="Residential heat configuration.",
    )

    cluster_heat_buses: bool = Field(
        True,
        description="Cluster residential and service heat buses in `prepare_sector_network.py <https://github.com/PyPSA/pypsa-eur-sec/blob/master/scripts/prepare_sector_network.py>`_ to one to save memory.",
    )
    heat_demand_cutout: str = Field("default", description="Heat demand cutout.")

    # Transport settings
    bev_dsm_restriction_value: float = Field(
        0.8,
        description="Adds a lower state of charge (SOC) limit for battery electric vehicles (BEV) to manage its own energy demand (DSM). Located in `build_transport_demand.py <https://github.com/PyPSA/pypsa-eur-sec/blob/master/scripts/build_transport_demand.py>`_. Set to 0 for no restriction on BEV DSM.",
    )
    bev_dsm_restriction_time: float = Field(
        7, description="Time at which SOC of BEV has to be dsm_restriction_value."
    )
    transport_heating_deadband_upper: float = Field(
        20.0,
        description="The maximum temperature in the vehicle. At higher temperatures, the energy required for cooling in the vehicle increases.",
    )
    transport_heating_deadband_lower: float = Field(
        15.0,
        description="The minimum temperature in the vehicle. At lower temperatures, the energy required for heating in the vehicle increases.",
    )
    ICE_lower_degree_factor: float = Field(
        0.375,
        description="Share increase in energy demand in internal combustion engine (ICE) for each degree difference between the cold environment and the minimum temperature.",
    )
    ICE_upper_degree_factor: float = Field(
        1.6,
        description="Share increase in energy demand in internal combustion engine (ICE) for each degree difference between the hot environment and the maximum temperature.",
    )
    EV_lower_degree_factor: float = Field(
        0.98,
        description="Share increase in energy demand in electric vehicles (EV) for each degree difference between the cold environment and the minimum temperature.",
    )
    EV_upper_degree_factor: float = Field(
        0.63,
        description="Share increase in energy demand in electric vehicles (EV) for each degree difference between the hot environment and the maximum temperature.",
    )
    bev_dsm: bool | int = Field(
        True,
        description="Add the option for battery electric vehicles (BEV) to participate in demand-side management (DSM).",
    )
    bev_dsm_availability: float = Field(
        0.5,
        description="The share for battery electric vehicles (BEV) that are able to do demand side management (DSM).",
    )
    bev_energy: float = Field(
        0.05, description="The average size of battery electric vehicles (BEV) in MWh."
    )
    bev_charge_efficiency: float = Field(
        0.9,
        description="Battery electric vehicles (BEV) charge and discharge efficiency.",
    )
    bev_charge_rate: float = Field(
        0.011,
        description="The power consumption for one electric vehicle (EV) in MWh. Value derived from 3-phase charger with 11 kW.",
    )
    bev_avail_max: float = Field(
        0.95,
        description="The maximum share plugged-in availability for passenger electric vehicles.",
    )
    bev_avail_mean: float = Field(
        0.8,
        description="The average share plugged-in availability for passenger electric vehicles.",
    )
    v2g: bool = Field(
        True,
        description="Allows feed-in to grid from EV battery. This is only enabled if BEV demand-side management is enabled, and the share of vehicles participating is V2G is given by `bev_dsm_availability`.",
    )

    land_transport_fuel_cell_share: dict[int, float] = Field(
        default_factory=lambda: {
            2020: 0,
            2025: 0,
            2030: 0,
            2035: 0,
            2040: 0,
            2045: 0,
            2050: 0,
        },
        description="The share of vehicles that uses fuel cells in a given year.",
    )
    land_transport_electric_share: dict[int, float] = Field(
        default_factory=lambda: {
            2020: 0,
            2025: 0.05,
            2030: 0.2,
            2035: 0.45,
            2040: 0.7,
            2045: 0.85,
            2050: 1,
        },
        description="The share of vehicles that uses electric vehicles (EV) in a given year.",
    )
    land_transport_ice_share: dict[int, float] = Field(
        default_factory=lambda: {
            2020: 1,
            2025: 0.95,
            2030: 0.8,
            2035: 0.55,
            2040: 0.3,
            2045: 0.15,
            2050: 0,
        },
        description="The share of vehicles that uses internal combustion engines (ICE) in a given year. What is not EV or FCEV is oil-fuelled ICE.",
    )

    transport_electric_efficiency: float = Field(
        53.19,
        description="The conversion efficiencies of electric vehicles in transport.",
    )
    transport_fuel_cell_efficiency: float = Field(
        30.003, description="The H2 conversion efficiencies of fuel cells in transport."
    )
    transport_ice_efficiency: float = Field(
        16.0712,
        description="The oil conversion efficiencies of internal combustion engine (ICE) in transport.",
    )

    agriculture_machinery_electric_share: float = Field(
        0.5, description="The share for agricultural machinery that uses electricity."
    )
    agriculture_machinery_oil_share: float = Field(
        0.5, description="The share for agricultural machinery that uses oil."
    )
    agriculture_machinery_fuel_efficiency: float = Field(
        0.7,
        description="The efficiency of electric-powered machinery in the conversion of electricity to meet agricultural needs.",
    )
    agriculture_machinery_electric_efficiency: float = Field(
        0.3,
        description="The efficiency of oil-powered machinery in the conversion of oil to meet agricultural needs.",
    )

    shipping_hydrogen_liquefaction: bool = Field(
        False,
        description="Whether to include liquefaction costs for hydrogen demand in shipping.",
    )
    shipping_hydrogen_share: dict[int, float] = Field(
        default_factory=lambda: {
            2020: 0,
            2025: 0,
            2030: 0,
            2035: 0,
            2040: 0,
            2045: 0,
            2050: 0,
        },
        description="The share of ships powered by hydrogen in a given year.",
    )
    shipping_methanol_share: dict[int, float] = Field(
        default_factory=lambda: {
            2020: 0,
            2025: 0,
            2030: 0.15,
            2035: 0.35,
            2040: 0.55,
            2045: 0.8,
            2050: 1,
        },
        description="The share of ships powered by methanol in a given year.",
    )
    shipping_oil_share: dict[int, float] = Field(
        default_factory=lambda: {
            2020: 1,
            2025: 1,
            2030: 0.85,
            2035: 0.65,
            2040: 0.45,
            2045: 0.2,
            2050: 0,
        },
        description="The share of ships powered by oil in a given year.",
    )
    shipping_methanol_efficiency: float = Field(
        0.46,
        description="The efficiency of methanol-powered ships in the conversion of methanol to meet shipping needs (propulsion). The efficiency increase from oil can be 10-15% higher according to the `IEA <https://www.iea-amf.org/app/webroot/files/file/Annex%20Reports/AMF_Annex_56.pdf>`_.",
    )
    shipping_oil_efficiency: float = Field(
        0.40,
        description="The efficiency of oil-powered ships in the conversion of oil to meet shipping needs (propulsion). Base value derived from 2011.",
    )

    aviation_demand_factor: float = Field(
        1.0,
        description="The proportion of demand for aviation compared to today's consumption.",
    )
    HVC_demand_factor: float = Field(
        1.0,
        description="The proportion of demand for high-value chemicals compared to today's consumption.",
    )

    time_dep_hp_cop: bool = Field(
        True,
        description="Consider the time dependent coefficient of performance (COP) of the heat pump.",
    )
    heat_pump_sink_T_individual_heating: float = Field(
        55.0,
        description="The temperature heat sink used in heat pumps based on DTU / large area radiators. The value is conservatively high to cover hot water and space heating in poorly-insulated buildings.",
    )

    reduce_space_heat_exogenously: bool = Field(
        True,
        description="Influence on space heating demand by a certain factor (applied before losses in district heating).",
    )
    reduce_space_heat_exogenously_factor: dict[int, float] = Field(
        default_factory=lambda: {
            2020: 0.10,
            2025: 0.09,
            2030: 0.09,
            2035: 0.11,
            2040: 0.16,
            2045: 0.21,
            2050: 0.29,
        },
        description="A positive factor can mean renovation or demolition of a building. If the factor is negative, it can mean an increase in floor area, increased thermal comfort, population growth. The default factors are determined by the `Eurocalc Homes and buildings decarbonization scenario <http://tool.european-calculator.eu/app/buildings/building-types-area/?levers=1ddd4444421213bdbbbddd44444ffffff11f411111221111211l212221>`_.",
    )

    retrofitting: _RetrofittingConfig = Field(
        default_factory=_RetrofittingConfig, description="Retrofitting configuration."
    )

    ttes: bool = Field(
        True,
        description="Enable tank thermal energy storage (TTES).",
    )
    ttes_individual_heating: bool = Field(
        True,
        description="Add TTES to individual heating when TTES is enabled. Set to false to restrict TTES to district heating.",
    )
    ttes_district_heating: bool = Field(
        True,
        description="Add TTES to district heating (urban central) when TTES is enabled. Set to false to restrict TTES to individual heating.",
    )
    boilers: bool = Field(
        True, description="Add option for transforming gas into heat using gas boilers."
    )
    resistive_heaters: bool = Field(
        True,
        description="Add option for transforming electricity into heat using resistive heaters (independently from gas boilers).",
    )
    oil_boilers: bool = Field(
        False, description="Add option for transforming oil into heat using boilers."
    )
    biomass_boiler: bool = Field(
        True, description="Add option for transforming biomass into heat using boilers."
    )
    overdimension_heat_generators: _OverdimensionHeatGeneratorsConfig = Field(
        default_factory=lambda: _OverdimensionHeatGeneratorsConfig(
            decentral=1.1, central=1.0
        ),
        description="Cost-only multipliers for heat-generator capital and overnight costs. They proxy the cost of peak capacity not represented by modeled heat-demand snapshots; they do not impose a capacity margin or change efficiency.",
    )

    chp: _CHPConfig = Field(
        default_factory=_CHPConfig, description="CHP configuration."
    )
    solar_thermal: bool = Field(
        True, description="Add option for using solar thermal to generate heat."
    )
    solar_cf_correction: float = Field(
        0.788457,
        description="The correction factor for the value provided by the solar thermal profile calculations.",
    )

    methanation: bool = Field(
        True,
        description="Add option for transforming hydrogen and CO2 into methane using methanation.",
    )
    coal_cc: bool = Field(
        False, description="Add option for coal CHPs with carbon capture."
    )
    dac: bool = Field(True, description="Add option for Direct Air Capture (DAC).")
    co2_vent: bool = Field(
        False,
        description="Add option for vent out CO2 from storages to the atmosphere.",
    )
    heat_vent: dict[str, bool] = Field(
        default_factory=lambda: {
            "urban central": True,
            "urban decentral": True,
            "rural": True,
        },
        description="Heat venting by area.",
    )
    marginal_cost_heat_vent: float = Field(
        0.02, description="The marginal cost of heat-venting in all heating systems."
    )

    allam_cycle_gas: bool = Field(
        False,
        description="Add option to include `Allam cycle gas power plants <https://en.wikipedia.org/wiki/Allam_power_cycle>`_.",
    )
    hydrogen_fuel_cell: bool = Field(
        True,
        description="Add option to include hydrogen fuel cell for re-electrification. Assuming OCGT technology costs.",
    )
    hydrogen_turbine: bool = Field(
        True,
        description="Add option to include hydrogen turbine for re-electrification. Assuming OCGT technology costs.",
    )
    SMR: bool = Field(
        True,
        description="Add option for transforming natural gas into hydrogen and CO2 using Steam Methane Reforming (SMR).",
    )
    SMR_cc: bool = Field(
        True,
        description="Add option for transforming natural gas into hydrogen and CO2 using Steam Methane Reforming (SMR) and Carbon Capture (CC).",
    )

    regional_oil_demand: bool = Field(
        True,
        description="Spatially resolve oil demand. Set to true if regional CO2 constraints needed.",
    )
    regional_coal_demand: bool = Field(False, description="Regional coal demand.")

    regional_co2_sequestration_potential: dict[str, Any] = Field(
        default_factory=lambda: {
            "enable": True,
            "attribute": [
                "conservative estimate Mt",
                "conservative estimate GAS Mt",
                "conservative estimate OIL Mt",
                "conservative estimate aquifer Mt",
            ],
            "include_onshore": False,
            "min_size": 3,
            "max_size": 25,
            "years_of_storage": 25,
        },
        description="Add option for regionally-resolved geological carbon dioxide sequestration potentials based on `CO2StoP <https://setis.ec.europa.eu/european-co2-storage-database_en>`_.",
    )
    co2_sequestration_potential: dict[int, float] = Field(
        default_factory=lambda: {
            2020: 0,
            2025: 0,
            2030: 40,
            2035: 100,
            2040: 180,
            2045: 250,
            2050: 250,
        },
        description="The potential of sequestering CO2 in Europe per year and investment period.",
    )
    co2_sequestration_cost: float = Field(
        30, description="The cost of sequestering a ton of CO2 (currency/tCO2)."
    )
    co2_sequestration_lifetime: int = Field(
        50, description="The lifetime of a CO2 sequestration site (years)."
    )
    co2_spatial: bool = Field(
        True,
        description="Add option to spatially resolve carrier representing stored carbon dioxide. This allows for more detailed modelling of CCUTS, e.g. regarding the capturing of industrial process emissions, usage as feedstock for electrofuels, transport of carbon dioxide, and geological sequestration sites.",
    )
    co2_network: bool = Field(
        True,
        description="Add option for planning a new carbon dioxide transmission network.",
    )
    co2_network_cost_factor: float = Field(
        1,
        description="The cost factor for the capital cost of the carbon dioxide transmission network.",
    )
    cc_fraction: float = Field(
        0.9,
        description="The default fraction of CO2 captured with post-combustion capture.",
    )

    hydrogen_underground_storage: bool = Field(
        True,
        description="Add options for storing hydrogen underground. Storage potential depends regionally.",
    )
    hydrogen_underground_storage_locations: list[str] = Field(
        default_factory=lambda: ["onshore", "nearshore"],
        description="The location where hydrogen underground storage can be located. Onshore, nearshore, offshore means it must be located more than 50 km away from the sea, within 50 km of the sea, or within the sea itself respectively.",
    )

    methanol: _MethanolConfig = Field(
        default_factory=_MethanolConfig, description="Methanol configuration."
    )

    ammonia: bool | str = Field(
        True,
        description='Add ammonia as a carrier. It can be either true (copperplated NH3), false (no NH3 carrier) or "regional" (regionalised NH3 without network).',
    )
    min_part_load_electrolysis: float = Field(
        0, description="The minimum unit dispatch (`p_min_pu`) for electrolysis."
    )
    min_part_load_fischer_tropsch: float = Field(
        0.5,
        description="The minimum unit dispatch (`p_min_pu`) for the Fischer-Tropsch process.",
    )
    min_part_load_methanolisation: float = Field(
        0.3,
        description="The minimum unit dispatch (`p_min_pu`) for the methanolisation process.",
    )
    min_part_load_methanation: float = Field(
        0.3, description="Minimum part load methanation."
    )

    use_fischer_tropsch_waste_heat: float = Field(
        0.25,
        description="Add option for using waste heat of Fischer Tropsch in district heating networks.",
    )
    use_haber_bosch_waste_heat: float = Field(
        0.25, description="Use Haber-Bosch waste heat."
    )
    use_methanolisation_waste_heat: float = Field(
        0.25, description="Use methanolisation waste heat."
    )
    use_methanation_waste_heat: float = Field(
        0.25, description="Use methanation waste heat."
    )
    use_fuel_cell_waste_heat: float = Field(
        1,
        description="Add option for using waste heat of fuel cells in district heating networks.",
    )
    use_electrolysis_waste_heat: float = Field(
        0.25,
        description="Add option for using waste heat of electrolysis in district heating networks.",
    )

    electricity_transmission_grid: bool = Field(
        True,
        description="Switch for enabling/disabling the electricity transmission grid.",
    )
    electricity_distribution_grid: bool = Field(
        True,
        description="Add a simplified exchange link between transmission and distribution levels. Household and decentral heat demand uses the distribution level; urban-central district heating remains at transmission level.",
    )
    electricity_distribution_grid_cost_factor: float = Field(
        1.0,
        description="Multiplies the investment cost of the electricity distribution grid.",
    )
    electricity_grid_connection: bool = Field(
        True,
        description="Add the cost of electricity grid connection for onshore wind and solar.",
    )

    transmission_efficiency: _TransmissionEfficiencyConfig = Field(
        default_factory=_TransmissionEfficiencyConfig,
        description="Transmission efficiency configuration.",
    )

    H2_network: bool = Field(True, description="Add option for new hydrogen pipelines.")
    gas_network: bool = Field(
        True,
        description="Add existing natural gas infrastructure, incl. LNG terminals, production and entry-points. The existing gas network is added with a lossless transport model. A length-weighted `k-edge augmentation algorithm <https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.connectivity.edge_augmentation.k_edge_augmentation.html#networkx.algorithms.connectivity.edge_augmentation.k_edge_augmentation>`_ can be run to add new candidate gas pipelines such that all regions of the model can be connected to the gas network. When activated, all the gas demands are regionally disaggregated as well.",
    )
    H2_retrofit: bool = Field(
        False,
        description="Add option for retrofiting existing pipelines to transport hydrogen.",
    )
    H2_retrofit_capacity_per_CH4: float = Field(
        0.6,
        description="The ratio for H2 capacity per original CH4 capacity of retrofitted pipelines. The `European Hydrogen Backbone (April, 2020) p.15 <https://gasforclimate2050.eu/wp-content/uploads/2020/07/2020_European-Hydrogen-Backbone_Report.pdf>`_ 60% of original natural gas capacity could be used in cost-optimal case as H2 capacity.",
    )
    gas_network_connectivity_upgrade: float = Field(
        1,
        description="The number of desired edge connectivity (k) in the length-weighted `k-edge augmentation algorithm <https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.connectivity.edge_augmentation.k_edge_augmentation.html#networkx.algorithms.connectivity.edge_augmentation.k_edge_augmentation>`_ used for the gas network.",
    )
    gas_distribution_grid: bool = Field(
        True, description="Add a gas distribution grid."
    )
    gas_distribution_grid_cost_factor: float = Field(
        1.0,
        description="Multiplier for the investment cost of the gas distribution grid.",
    )

    biomass_spatial: bool = Field(
        True, description="Add option for resolving biomass demand regionally."
    )
    biomass_transport: bool = Field(
        False, description="Add option for transporting solid biomass between nodes."
    )
    biogas_upgrading: bool = Field(True, description="Biogas upgrading.")
    biogas_upgrading_cc: bool = Field(
        False, description="Add option to capture CO2 from biomass upgrading."
    )

    conventional_generation: dict[str, str] = Field(
        default_factory=lambda: {"OCGT": "gas", "CCGT": "gas"},
        description="Add a more detailed description of conventional carriers. Any power generation requires the consumption of fuel from nodes representing that fuel.",
    )

    biomass_to_liquid: bool = Field(
        True,
        description="Add option for transforming solid biomass into liquid fuel with the same properties as oil.",
    )
    biomass_to_liquid_cc: bool = Field(
        False,
        description="Add option for transforming solid biomass into liquid fuel with the same properties as oil with carbon capture.",
    )
    electrobiofuels: bool = Field(True, description="Electrobiofuels.")
    biosng: bool = Field(
        False,
        description="Add option for transforming solid biomass into synthesis gas with the same properties as natural gas.",
    )
    biosng_cc: bool = Field(
        False,
        description="Add option for transforming solid biomass into synthesis gas with the same properties as natural gas with carbon capture.",
    )
    bioH2: bool = Field(
        False,
        description="Add option for transforming solid biomass into hydrogen with carbon capture.",
    )
    municipal_solid_waste: bool = Field(
        False, description="Add option for municipal solid waste."
    )

    limit_max_growth: _LimitMaxGrowthConfig = Field(
        default_factory=_LimitMaxGrowthConfig,
        description="Limit max growth configuration.",
    )
    enhanced_geothermal: _EnhancedGeothermalConfig = Field(
        default_factory=_EnhancedGeothermalConfig,
        description="Enhanced geothermal configuration.",
    )
    solid_biomass_import: _SolidBiomassImportConfig = Field(
        default_factory=_SolidBiomassImportConfig,
        description="Solid biomass import configuration.",
    )
    imports: _ImportsConfig = Field(
        default_factory=_ImportsConfig, description="Imports configuration."
    )

    @model_validator(mode="after")
    def validate_waste_heat_utilisation_factors(self):
        """
        Ensure every PtX waste heat source in ``heat_sources.urban central``
        has a non-zero utilisation factor (e.g. ``use_fischer_tropsch_waste_heat``).

        Without this, ``prepare_sector_network.add_waste_heat()`` would wire a zero-efficiency link, so the source would be listed but never contribute heat.
        """
        urban_central_sources = self.heat_sources.get(HeatSystemType.URBAN_CENTRAL, [])
        for source in urban_central_sources:
            option_key = source.waste_heat_option_key
            if option_key is None:
                continue
            utilisation = getattr(self, option_key, 0)
            if not utilisation:
                raise ValueError(
                    f"'{source.value}' is in heat_sources.urban central but "
                    f"'{option_key}' is 0 or unset. Either set it to a value "
                    f"in (0, 1] or remove '{source.value}' from heat_sources."
                )
        return self

    @model_validator(mode="after")
    def validate_heat_source_temperatures(self):
        """
        Ensure every config-temperature heat source (geothermal, PtX waste)
        has an entry in ``district_heating.heat_source_temperatures``.

        These temperatures are needed by ``build_heat_source_profiles``
        to compute COPs and
        direct-use / preheating / boosting ratios.
        """
        configured_temps = self.district_heating.heat_source_temperatures
        for system_type, sources in self.heat_sources.items():
            for source in sources:
                if (
                    source.temperature_from_config
                    and source.value not in configured_temps
                ):
                    raise ValueError(
                        f"'{source.value}' is in heat_sources.{system_type.value} "
                        f"but has no entry in district_heating."
                        f"heat_source_temperatures. Add "
                        f"'heat_source_temperatures.{source.value}: <°C>'. "
                        f"Configured: {list(configured_temps.keys())}"
                    )
        return self

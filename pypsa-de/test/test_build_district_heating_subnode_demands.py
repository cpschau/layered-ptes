# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

import geopandas as gpd
import pandas as pd
import pytest
from pydantic import ValidationError

from scripts.build_district_heating_subnode_demands import (
    RAW_DEMAND_COLUMN,
    extend_district_heat_share,
    extend_industrial_demand,
    extend_pop_weighted_energy_totals,
    extend_pop_weighted_heat_totals,
    resolve_demand_allocation,
    resolve_subnode_demands,
)
from scripts.lib.validation.config.sector import _SubnodesConfig


def _model_inputs(
    useful_heat_mwh=(200.0, 200.0),
    district_heat_mwh=(100.0, 100.0),
):
    """Return two simple German parent regions with loss-free heat demand."""
    nodes = pd.Index([f"DE{i}" for i in range(len(useful_heat_mwh))])
    useful_heat_mwh = pd.Series(useful_heat_mwh, index=nodes, dtype=float)
    district_heat_mwh = pd.Series(district_heat_mwh, index=nodes, dtype=float)

    # Energy and heat totals use TWh. Useful heat is split equally between
    # residential water heat (energy totals) and space heat (heat totals).
    energy = pd.DataFrame(
        {
            "total residential water": useful_heat_mwh / 2 / 1e6,
            "total residential space": useful_heat_mwh / 2 / 1e6,
        },
        index=nodes,
    )
    heat = pd.DataFrame(
        {"total residential space": useful_heat_mwh / 2 / 1e6},
        index=nodes,
    )
    district_share = pd.DataFrame(
        {
            "original district heat share": district_heat_mwh / useful_heat_mwh,
            "district fraction of node": district_heat_mwh / useful_heat_mwh,
            "urban fraction": 1.0,
        },
        index=nodes,
    )
    efficiencies = pd.DataFrame(index=pd.Index(["DE"], name="country"))
    return district_share, energy, heat, efficiencies


def _subnodes(demands_mwh):
    return gpd.GeoDataFrame(
        {
            "cluster": [f"DE{i}" for i in range(len(demands_mwh))],
            "name": [f"DE{i} City" for i in range(len(demands_mwh))],
            "yearly_heat_demand_MWh": demands_mwh,
        }
    )


def _resolve(demands_mwh, mode, **kwargs):
    district_share, energy, heat, efficiencies = _model_inputs()
    effective, residual = resolve_subnode_demands(
        _subnodes(demands_mwh),
        district_share,
        energy,
        heat,
        efficiencies,
        district_heating_loss=0.0,
        demand_allocation=mode,
        **kwargs,
    )
    return effective, residual


def _assert_conserved(effective, residual, total=200.0):
    assert residual.ge(0.0).all()
    assert effective["yearly_heat_demand_MWh"].ge(0.0).all()
    assert effective["yearly_heat_demand_MWh"].sum() + residual.sum() == (
        pytest.approx(total)
    )


def test_base_region_capped_scales_only_the_overfull_parent():
    effective, residual = _resolve([120.0, 20.0], "base_region_capped")

    assert effective[RAW_DEMAND_COLUMN].tolist() == [120.0, 20.0]
    assert effective["yearly_heat_demand_MWh"].tolist() == pytest.approx([100.0, 20.0])
    assert effective["demand_scaling_factor"].tolist() == pytest.approx(
        [100 / 120, 1.0]
    )
    assert residual.tolist() == pytest.approx([0.0, 80.0])
    _assert_conserved(effective, residual)


def test_country_capped_uses_other_parent_residual_as_donor():
    effective, residual = _resolve([120.0, 20.0], "country_capped")

    assert effective["yearly_heat_demand_MWh"].tolist() == pytest.approx([120.0, 20.0])
    assert residual.tolist() == pytest.approx([0.0, 60.0])
    _assert_conserved(effective, residual)


def test_country_capped_scales_cities_when_they_exceed_national_demand():
    effective, residual = _resolve([140.0, 100.0], "country_capped")

    country_factor = 200.0 / 240.0
    assert effective["yearly_heat_demand_MWh"].tolist() == pytest.approx(
        [140.0 * country_factor, 100.0 * country_factor]
    )
    assert residual.tolist() == pytest.approx([0.0, 0.0])
    _assert_conserved(effective, residual)


def test_uncapped_retains_the_expected_local_excess():
    effective, residual = _resolve([120.0, 20.0], "uncapped")

    assert effective["yearly_heat_demand_MWh"].tolist() == pytest.approx([120.0, 20.0])
    assert residual.tolist() == pytest.approx([0.0, 80.0])
    assert effective["yearly_heat_demand_MWh"].sum() + residual.sum() == (
        pytest.approx(220.0)
    )


def test_isi_scale_is_applied_before_the_local_parent_cap():
    effective, residual = _resolve(
        [80.0, 20.0],
        "isi_scaled",
        isi_scale_by_country=pd.Series({"DE": 2.0}),
    )

    assert effective[RAW_DEMAND_COLUMN].tolist() == [80.0, 20.0]
    assert effective["yearly_heat_demand_MWh"].tolist() == pytest.approx([100.0, 40.0])
    assert effective["demand_scaling_factor"].tolist() == pytest.approx([1.25, 2.0])
    assert residual.tolist() == pytest.approx([0.0, 60.0])
    _assert_conserved(effective, residual)


def test_legacy_isi_flag_and_allocation_mode_validation():
    config = {
        "sector": {"district_heating": {"subnodes": {"use_isi_data_assumptions": True}}}
    }
    assert resolve_demand_allocation(config) == "isi_scaled"
    assert (
        _SubnodesConfig(use_isi_data_assumptions=True).demand_allocation == "isi_scaled"
    )
    assert (
        _SubnodesConfig(
            demand_allocation="country_capped",
            use_isi_data_assumptions=True,
        ).demand_allocation
        == "isi_scaled"
    )

    with pytest.raises(ValueError, match="Unknown district-heating subnode"):
        resolve_demand_allocation(
            {
                "sector": {
                    "district_heating": {
                        "subnodes": {"demand_allocation": "not-a-mode"}
                    }
                }
            }
        )

    with pytest.raises(ValidationError, match="demand_allocation"):
        _SubnodesConfig(demand_allocation="not-a-mode")


def test_uncapped_rejects_city_demand_above_all_parent_useful_heat():
    district_share, energy, heat, efficiencies = _model_inputs(
        useful_heat_mwh=(200.0,), district_heat_mwh=(100.0,)
    )

    with pytest.raises(ValueError, match="exceeds its parent region's total useful"):
        resolve_subnode_demands(
            _subnodes([201.0]),
            district_share,
            energy,
            heat,
            efficiencies,
            district_heating_loss=0.0,
            demand_allocation="uncapped",
        )


def test_resolved_demand_propagates_through_all_extended_demand_tables():
    district_share, energy, heat, efficiencies = _model_inputs(
        useful_heat_mwh=(200.0,), district_heat_mwh=(100.0,)
    )
    effective, residual = resolve_subnode_demands(
        _subnodes([120.0]),
        district_share,
        energy,
        heat,
        efficiencies,
        district_heating_loss=0.0,
        demand_allocation="base_region_capped",
    )

    extended_share = extend_district_heat_share(
        district_share,
        effective,
        energy,
        heat,
        efficiencies,
        district_heating_loss=0.0,
        parent_dh_residual_mwh=residual,
    )
    extended_energy = extend_pop_weighted_energy_totals(
        energy,
        heat,
        effective,
        efficiencies,
        district_heating_loss=0.0,
    )
    extended_heat = extend_pop_weighted_heat_totals(
        heat,
        energy,
        effective,
        efficiencies,
        district_heating_loss=0.0,
    )
    industry = pd.DataFrame({"low-temperature heat": [50.0 / 1e6]}, index=["DE0"])
    extended_industry = extend_industrial_demand(
        industry,
        effective,
        district_share,
        energy,
        heat,
        efficiencies,
        district_heating_loss=0.0,
    )

    assert effective.at[0, RAW_DEMAND_COLUMN] == 120.0
    assert effective.at[0, "yearly_heat_demand_MWh"] == pytest.approx(100.0)
    assert extended_share.at["DE0 City", "district fraction of node"] == 1.0
    assert extended_share.at["DE0", "district fraction of node"] == 0.0

    for column in energy.columns:
        assert extended_energy.at["DE0 City", column] == pytest.approx(
            energy.at["DE0", column] / 2
        )
        assert extended_energy.loc[["DE0", "DE0 City"], column].sum() == (
            pytest.approx(energy.at["DE0", column])
        )
    for column in heat.columns:
        assert extended_heat.at["DE0 City", column] == pytest.approx(
            heat.at["DE0", column] / 2
        )
        assert extended_heat.loc[["DE0", "DE0 City"], column].sum() == pytest.approx(
            heat.at["DE0", column]
        )

    assert extended_industry.at["DE0 City", "low-temperature heat"] == (
        pytest.approx(50.0 / 1e6)
    )
    assert extended_industry["low-temperature heat"].sum() == pytest.approx(
        industry["low-temperature heat"].sum()
    )

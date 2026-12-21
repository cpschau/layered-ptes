# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Fossil fuel-supply stores must not create a degenerate capex artefact.

Coal/lignite/uranium are supplied on demand by an extendable generator, so the
buffering store is vestigial. Left extendable with the 0.1 EUR/MWh placeholder
cost its ``e_nom`` is degenerate under barrier-without-crossover, inflating the
capex statistic and breaking cross-run TOTEX comparisons. It must be pinned to a
fixed zero. Gas keeps its real, priced storage.
"""

from types import SimpleNamespace

import pandas as pd
import pypsa
import pytest

from scripts.prepare_sector_network import add_carrier_buses


def _spatial(carrier):
    ns = SimpleNamespace()
    setattr(
        ns,
        carrier,
        SimpleNamespace(nodes=pd.Index([f"EU {carrier}"]), locations=pd.Index(["EU"])),
    )
    return ns


def _costs():
    idx = ["coal", "lignite", "uranium", "gas", "gas storage"]
    return pd.DataFrame(
        {
            "fuel": [8.0, 6.0, 3.0, 25.0, 0.0],
            "capital_cost": [0.0, 0.0, 0.0, 0.0, 17.85],
            "investment": [0.0, 0.0, 0.0, 0.0, 300.0],
            "CO2 intensity": [0.34, 0.4, 0.0, 0.2, 0.0],
        },
        index=idx,
    )


def _options(fossil_fuels=True):
    return {"fossil_fuels": fossil_fuels}


CF_INDUSTRY = {"oil_refining_emissions": 0.0, "gas_compression_losses": 0.0}


@pytest.mark.parametrize("carrier", ["coal", "lignite", "uranium"])
def test_ondemand_fossil_store_is_pinned_to_zero(carrier):
    n = pypsa.Network()
    add_carrier_buses(
        n, carrier, _costs(), _spatial(carrier), _options(), CF_INDUSTRY
    )
    store = n.stores.loc[f"EU {carrier} Store"]
    assert not store.e_nom_extendable
    assert store.e_nom == 0.0
    # The on-demand supply generator is still present.
    assert f"EU {carrier}" in n.generators.index


def test_priced_gas_store_stays_extendable():
    n = pypsa.Network()
    add_carrier_buses(n, "gas", _costs(), _spatial("gas"), _options(), CF_INDUSTRY)
    store = n.stores.loc["EU gas Store"]
    assert store.e_nom_extendable
    assert store.capital_cost == pytest.approx(17.85)


def test_store_stays_extendable_without_on_demand_supply():
    # With fossil_fuels disabled no supply generator is added, so pinning the
    # store to zero would remove the only buffer: keep it extendable.
    n = pypsa.Network()
    add_carrier_buses(
        n, "coal", _costs(), _spatial("coal"), _options(fossil_fuels=False), CF_INDUSTRY
    )
    assert n.stores.loc["EU coal Store"].e_nom_extendable
    assert "EU coal" not in n.generators.index

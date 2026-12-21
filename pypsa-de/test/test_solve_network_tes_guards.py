from contextlib import nullcontext
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts.definitions.tes_carrier import TesCarrier
from scripts.lib import tes_constraints
from scripts.lib.tes_constraints import _thermal_storage_constraints_enabled


def fake_network(buses=(), link_carriers=()):
    """Stub with just the tables ``add_tes_constraints`` inspects itself."""
    return SimpleNamespace(
        buses=SimpleNamespace(index=pd.Index(list(buses))),
        links=pd.DataFrame({"carrier": list(link_carriers)}, dtype=str),
    )


def config_with_storage(*, ttes=False, ptes=False):
    return {
        "sector": {
            "ttes": ttes,
            "district_heating": {
                "ptes": {"enable": ptes, "booster_shared_capacity": False},
            },
        }
    }


def test_each_thermal_storage_enables_shared_constraints():
    assert _thermal_storage_constraints_enabled(config_with_storage(ttes=True))
    assert _thermal_storage_constraints_enabled(config_with_storage(ptes=True))
    assert not _thermal_storage_constraints_enabled(config_with_storage())


def test_tes_constraint_orchestration_preserves_call_order(monkeypatch):
    events = []

    class DatasetContext:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            events.append("close")

    dataset = DatasetContext()
    network = fake_network(buses=["node urban central heat"])

    monkeypatch.setattr(
        tes_constraints,
        "add_tes_potential_constraints",
        lambda n: events.append("potential"),
    )
    monkeypatch.setattr(tes_constraints, "_has_layered_ptes", lambda n: True)
    monkeypatch.setattr(
        tes_constraints,
        "add_TES_energy_to_power_ratio_constraints",
        lambda n, include_water_pits: events.append(
            ("energy_to_power", include_water_pits)
        ),
    )
    monkeypatch.setattr(
        tes_constraints,
        "add_TES_charger_ratio_constraints",
        lambda n, include_water_pits: events.append(
            ("charger_ratio", include_water_pits)
        ),
    )
    monkeypatch.setattr(
        tes_constraints.xr,
        "open_dataset",
        lambda path: events.append(("open", path)) or dataset,
    )
    for name, event in [
        ("add_layered_ptes_volume_capacity_constraint", "volume"),
        ("add_layered_ptes_interlayer_flow_constraint", "interlayer"),
        ("add_layered_ptes_heat_pump_capacity_constraint", "heat_pump"),
        ("add_layered_ptes_aggregate_throughput_constraint", "throughput"),
        ("add_ptes_top_charging_network_base_constraint", "network_base"),
    ]:
        monkeypatch.setattr(
            tes_constraints,
            name,
            lambda *args, event=event: events.append(event),
        )
    monkeypatch.setattr(
        tes_constraints,
        "add_ptes_top_charging_asset_constraints",
        lambda n: events.append("top_charging"),
    )

    tes_constraints.add_tes_constraints(
        network,
        config_with_storage(ttes=True, ptes=True),
        ptes_operations="ptes.nc",
    )

    assert events == [
        "potential",
        ("energy_to_power", False),
        ("charger_ratio", False),
        ("open", "ptes.nc"),
        "volume",
        "interlayer",
        "heat_pump",
        "throughput",
        "network_base",
        "close",
        "top_charging",
    ]


def test_layered_ptes_requires_operations_dataset(monkeypatch):
    network = fake_network()
    monkeypatch.setattr(
        tes_constraints, "add_tes_potential_constraints", lambda n: None
    )
    monkeypatch.setattr(tes_constraints, "_has_layered_ptes", lambda n: True)

    with pytest.raises(ValueError, match="build_ptes_operations"):
        tes_constraints.add_tes_constraints(
            network,
            config_with_storage(),
            ptes_operations=None,
        )


def test_non_layered_tes_does_not_require_operations_dataset(monkeypatch):
    network = fake_network()
    monkeypatch.setattr(
        tes_constraints, "add_tes_potential_constraints", lambda n: None
    )
    monkeypatch.setattr(tes_constraints, "_has_layered_ptes", lambda n: False)

    tes_constraints.add_tes_constraints(
        network,
        config_with_storage(),
        ptes_operations=None,
    )


def test_simple_pit_charging_to_the_top_requires_operations_dataset(monkeypatch):
    network = fake_network(link_carriers=[str(TesCarrier.PTES_NETWORK_BASE)])
    monkeypatch.setattr(
        tes_constraints, "add_tes_potential_constraints", lambda n: None
    )
    monkeypatch.setattr(tes_constraints, "_has_layered_ptes", lambda n: False)

    with pytest.raises(ValueError, match="build_ptes_operations"):
        tes_constraints.add_tes_constraints(
            network,
            config_with_storage(),
            ptes_operations=None,
        )


@pytest.mark.parametrize("shared", [False, True])
def test_booster_shared_capacity_reaches_the_heat_pump_constraint(monkeypatch, shared):
    calls = []
    monkeypatch.setattr(
        tes_constraints, "add_tes_potential_constraints", lambda n: None
    )
    monkeypatch.setattr(tes_constraints, "_has_layered_ptes", lambda n: True)
    monkeypatch.setattr(tes_constraints.xr, "open_dataset", lambda path: nullcontext())
    for name in [
        "add_layered_ptes_volume_capacity_constraint",
        "add_layered_ptes_interlayer_flow_constraint",
        "add_layered_ptes_aggregate_throughput_constraint",
        "add_ptes_top_charging_network_base_constraint",
        "add_ptes_top_charging_asset_constraints",
    ]:
        monkeypatch.setattr(tes_constraints, name, lambda *args: None)
    monkeypatch.setattr(
        tes_constraints,
        "add_layered_ptes_heat_pump_capacity_constraint",
        lambda n, shared_capacity: calls.append(shared_capacity),
    )
    config = config_with_storage()
    config["sector"]["district_heating"]["ptes"]["booster_shared_capacity"] = shared

    tes_constraints.add_tes_constraints(
        fake_network(), config, ptes_operations="ptes.nc"
    )

    assert calls == [shared]

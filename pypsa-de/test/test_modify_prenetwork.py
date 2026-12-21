# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

import ast
from pathlib import Path

import pandas as pd
import pypsa
import pytest

from scripts import fix_foreign_investments as foreign_investments


def _load_foreign_investments_module():
    return foreign_investments


def test_modify_prenetwork_imports_thin_foreign_fix_orchestrator():
    tree = ast.parse(Path("scripts/pypsa-de/modify_prenetwork.py").read_text())
    imports = {
        alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        and node.module == "scripts.fix_foreign_investments"
        for alias in node.names
    }

    assert imports == {"fix_and_assert_foreign_investments"}


def test_foreign_fix_maps_config_then_audits_in_order(monkeypatch):
    calls = []

    def record_fix(*args):
        calls.append(("fix", args))

    def record_audit(*args):
        calls.append(("audit", args))

    monkeypatch.setattr(foreign_investments, "fix_foreign_investments", record_fix)
    monkeypatch.setattr(
        foreign_investments, "assert_foreign_investments_fixed", record_audit
    )
    n = object()
    n_ref = object()
    fix_cfg = {
        "slack": 0.12,
        "nom_min": False,
        "nom_max": True,
        "unfix_virtual_components": True,
        "lines_only": False,
    }

    foreign_investments.fix_and_assert_foreign_investments(n, n_ref, fix_cfg)

    assert calls == [
        ("fix", (n, n_ref, 0.12, False, True, True, False)),
        ("audit", (n, n_ref, fix_cfg)),
    ]


def test_apply_capacity_limits_leaves_nom_max_unchanged_when_disabled():
    module = _load_foreign_investments_module()

    n = pypsa.Network()
    n.add("Bus", "FR0", country="FR")
    n.add(
        "Generator",
        "FR wind",
        bus="FR0",
        carrier="offwind-ac",
        p_nom=1.0,
        p_nom_extendable=True,
        p_nom_min=0.0,
        p_nom_max=10.0,
    )
    n.generators.loc["FR wind", "p_nom_opt"] = 1.0

    baseline_component = n.generators.copy()
    baseline_component.loc["FR wind", "p_nom_opt"] = 7.0
    baseline_component.loc["FR wind", "p_nom_min"] = 0.0
    baseline_component.loc["FR wind", "p_nom_max"] = 9.0

    module._apply_capacity_limits(
        n=n,
        component_type="Generator",
        indices=pd.Index(["FR wind"]),
        baseline_component=baseline_component,
        slack=0.1,
        nom_min=True,
        nom_max=False,
        unfix_virtual_components=False,
    )

    assert n.generators.loc["FR wind", "p_nom_min"] == pytest.approx(6.3)
    assert n.generators.loc["FR wind", "p_nom_max"] == pytest.approx(10.0)


def test_bounded_foreign_fix_applies_min_max_slack_without_pinning():
    module = _load_foreign_investments_module()

    n = pypsa.Network()
    n.add("Bus", "FR0", country="FR")
    n.add(
        "Generator",
        "FR wind",
        bus="FR0",
        p_nom_extendable=True,
        p_nom_min=0.0,
        p_nom_max=20.0,
    )
    n_ref = n.copy()
    n_ref.generators.loc["FR wind", "p_nom_opt"] = 7.2
    n_ref.generators.loc["FR wind", "p_nom_min"] = 2.0
    n_ref.generators.loc["FR wind", "p_nom_max"] = 9.0

    module.fix_foreign_investments(
        n,
        n_ref,
        slack=0.1,
        nom_min=True,
        nom_max=True,
    )

    assert n.generators.loc["FR wind", "p_nom_min"] == pytest.approx(6.48)
    assert n.generators.loc["FR wind", "p_nom_max"] == pytest.approx(8.8)
    assert n.generators.loc["FR wind", "p_nom_extendable"]


def test_foreign_fix_maps_reference_capacities_by_component_name():
    module = _load_foreign_investments_module()

    n = pypsa.Network()
    n.add("Bus", "FR0", country="FR")
    n.add(
        "Generator",
        ["FR matched", "FR current only"],
        bus="FR0",
        p_nom_extendable=True,
    )
    n_ref = pypsa.Network()
    n_ref.add("Bus", "FR0", country="FR")
    n_ref.add(
        "Generator",
        ["FR matched", "FR reference only"],
        bus="FR0",
        p_nom_extendable=True,
    )
    n_ref.generators.loc["FR matched", "p_nom_opt"] = 7.0
    n_ref.generators.loc["FR reference only", "p_nom_opt"] = 11.0

    module.fix_foreign_investments(
        n,
        n_ref,
        slack=0,
        nom_min=True,
        nom_max=True,
    )

    assert n.generators.loc["FR matched", "p_nom"] == pytest.approx(7.0)
    assert not n.generators.loc["FR matched", "p_nom_extendable"]
    assert n.generators.loc["FR current only", "p_nom_extendable"]


def test_cross_border_matching_uses_strict_prefixes_and_all_link_ports():
    module = _load_foreign_investments_module()
    links = pd.DataFrame(
        {
            "bus0": ["DE0", "DE0", "DE0", "FR0", "FR0"],
            "bus1": ["DE1", "NODE_FR", "FR0", "FR1", "FR1"],
            "bus3": ["FR0", "", "", "", ""],
        },
        index=["multiport", "substring", "direct", "foreign", "EU aggregate"],
    )

    cross_border = module._get_component_mask(links, "DE", ["FR"])
    non_german = module._identify_non_german(links, "Link", ["FR"])

    assert cross_border.to_dict() == {
        "multiport": True,
        "substring": False,
        "direct": True,
        "foreign": False,
        "EU aggregate": False,
    }
    assert non_german.to_dict() == {
        "multiport": True,
        "substring": False,
        "direct": True,
        "foreign": True,
        "EU aggregate": False,
    }


def test_lines_only_pins_foreign_line_to_reference_optimum():
    module = _load_foreign_investments_module()

    n = pypsa.Network()
    n.add("Bus", "DE0", country="DE", v_nom=380)
    n.add("Bus", "FR0", country="FR", v_nom=380)
    n.add(
        "Line",
        "DE-FR",
        bus0="DE0",
        bus1="FR0",
        x=0.1,
        r=0.01,
        s_nom=2.0,
        s_nom_extendable=True,
        s_nom_min=2.0,
        s_nom_max=10.0,
    )
    n.add(
        "Generator",
        "FR wind",
        bus="FR0",
        p_nom_extendable=True,
        p_nom_max=20.0,
    )
    n.add(
        "Link",
        "DE-FR DC",
        bus0="DE0",
        bus1="FR0",
        carrier="DC",
        p_nom=2.0,
        p_nom_extendable=True,
        p_nom_max=10.0,
    )
    n_ref = n.copy()
    n_ref.lines.loc["DE-FR", "s_nom_opt"] = 7.0
    n_ref.generators.loc["FR wind", "p_nom_opt"] = 11.0
    n_ref.links.loc["DE-FR DC", "p_nom_opt"] = 9.0

    module.fix_foreign_investments(
        n,
        n_ref,
        slack=0,
        nom_min=True,
        nom_max=True,
        lines_only=True,
    )

    assert n.lines.loc["DE-FR", "s_nom"] == pytest.approx(7.0)
    assert not n.lines.loc["DE-FR", "s_nom_extendable"]
    assert n.generators.loc["FR wind", "p_nom_extendable"]
    assert n.links.loc["DE-FR DC", "p_nom"] == pytest.approx(2.0)
    assert n.links.loc["DE-FR DC", "p_nom_extendable"]
    module.assert_foreign_investments_fixed(
        n,
        n_ref,
        {
            "nom_min": True,
            "nom_max": True,
            "slack": 0,
            "lines_only": True,
        },
    )


def test_full_foreign_fix_pins_foreign_dc_link():
    module = _load_foreign_investments_module()

    n = pypsa.Network()
    n.add("Bus", "DE0", country="DE")
    n.add("Bus", "FR0", country="FR")
    n.add(
        "Link",
        "DE-FR DC",
        bus0="DE0",
        bus1="FR0",
        carrier="DC",
        p_nom=2.0,
        p_nom_extendable=True,
        p_nom_max=10.0,
    )
    n_ref = n.copy()
    n_ref.links.loc["DE-FR DC", "p_nom_opt"] = 7.0

    module.fix_foreign_investments(
        n,
        n_ref,
        slack=0,
        nom_min=True,
        nom_max=True,
        lines_only=False,
    )

    assert n.links.loc["DE-FR DC", "p_nom"] == pytest.approx(7.0)
    assert not n.links.loc["DE-FR DC", "p_nom_extendable"]
    module.assert_foreign_investments_fixed(
        n,
        n_ref,
        {
            "nom_min": True,
            "nom_max": True,
            "slack": 0,
            "lines_only": False,
        },
    )


def test_exact_foreign_fix_can_leave_virtual_links_expandable():
    module = _load_foreign_investments_module()

    n = pypsa.Network()
    n.add("Bus", "FR0", country="FR")
    n.add(
        "Link",
        "FR industry gas",
        bus0="FR0",
        bus1="FR0",
        carrier="gas for industry",
        p_nom_extendable=True,
    )
    n_ref = n.copy()
    n_ref.links.loc["FR industry gas", "p_nom_opt"] = 7.0

    module.fix_foreign_investments(
        n,
        n_ref,
        slack=0,
        nom_min=True,
        nom_max=True,
        unfix_virtual_components=True,
    )

    assert n.links.loc["FR industry gas", "p_nom"] == pytest.approx(7.0)
    assert n.links.loc["FR industry gas", "p_nom_extendable"]
    module.assert_foreign_investments_fixed(
        n,
        n_ref,
        {
            "nom_min": True,
            "nom_max": True,
            "slack": 0,
            "lines_only": False,
            "unfix_virtual_components": True,
        },
    )


def test_exact_full_fix_zeros_unmatched_foreign_tes_but_not_routing():
    module = _load_foreign_investments_module()

    n = pypsa.Network()
    n.add("Bus", "DE0", country="DE")
    n.add("Bus", "FR0", country="FR")
    n.add(
        "Store",
        "FR PTES",
        bus="FR0",
        carrier="urban central water pits",
        e_nom=5.0,
        e_nom_extendable=True,
        capital_cost=1.0,
    )
    n.add(
        "Store",
        "DE PTES",
        bus="DE0",
        carrier="urban central water pits",
        e_nom=6.0,
        e_nom_extendable=True,
        capital_cost=1.0,
    )
    for suffix in ["charger", "discharger"]:
        n.add(
            "Link",
            f"FR PTES {suffix}",
            bus0="FR0",
            bus1="FR0",
            carrier=f"urban central water pits {suffix}",
            p_nom=2.0,
            p_nom_extendable=True,
        )
    n.add(
        "Link",
        "FR PTES layer heat pump",
        bus0="FR0",
        bus1="FR0",
        carrier="urban central ptes layer 2 heat pump",
        p_nom=3.0,
        p_nom_extendable=True,
        capital_cost=1.0,
    )
    n.add(
        "Link",
        "FR geothermal heat utilisation",
        bus0="FR0",
        bus1="FR0",
        carrier="urban central geothermal heat utilisation",
        p_nom=4.0,
        p_nom_extendable=True,
    )
    n.add(
        "Generator",
        "FR electrolysis_waste heat vent",
        bus="FR0",
        carrier="urban central electrolysis_waste heat vent",
        p_nom=4.0,
        p_nom_extendable=True,
    )
    n_ref = pypsa.Network()
    n_ref.add("Bus", "DE0", country="DE")
    n_ref.add("Bus", "FR0", country="FR")

    module.fix_foreign_investments(
        n,
        n_ref,
        slack=0,
        nom_min=True,
        nom_max=True,
        lines_only=False,
    )

    assert n.stores.loc["FR PTES", "e_nom"] == 0
    assert not n.stores.loc["FR PTES", "e_nom_extendable"]
    assert n.links.loc[["FR PTES charger", "FR PTES discharger"], "p_nom"].eq(0).all()
    assert not n.links.loc[
        ["FR PTES charger", "FR PTES discharger"], "p_nom_extendable"
    ].any()
    assert n.links.loc["FR PTES layer heat pump", "p_nom"] == 0
    assert not n.links.loc["FR PTES layer heat pump", "p_nom_extendable"]

    assert n.stores.loc["DE PTES", "e_nom_extendable"]
    assert n.links.loc["FR geothermal heat utilisation", "p_nom_extendable"]
    assert n.generators.loc["FR electrolysis_waste heat vent", "p_nom_extendable"]

    module.assert_foreign_investments_fixed(
        n,
        n_ref,
        {
            "nom_min": True,
            "nom_max": True,
            "slack": 0,
            "lines_only": False,
            "unfix_virtual_components": True,
        },
    )


def test_exact_foreign_fix_unfixes_heat_routing_but_pins_dc():
    module = _load_foreign_investments_module()

    n = pypsa.Network()
    n.add("Bus", "DE0", country="DE")
    n.add("Bus", "FR0", country="FR")
    n.add("Bus", "FR heat source", country="FR")
    n.add("Bus", "FR heat", country="FR")
    n.add(
        "Generator",
        "FR waste heat vent",
        bus="FR heat source",
        carrier="urban central electrolysis_waste heat vent",
        p_nom_extendable=True,
    )
    n.add(
        "Link",
        "FR waste heat utilisation",
        bus0="FR heat source",
        bus1="FR heat",
        carrier="urban central electrolysis_waste heat utilisation",
        p_nom_extendable=True,
    )
    n.add(
        "Link",
        "DE-FR DC",
        bus0="DE0",
        bus1="FR0",
        carrier="DC",
        p_nom=2.0,
        p_nom_extendable=True,
    )
    n_ref = n.copy()
    n_ref.generators.loc["FR waste heat vent", "p_nom_opt"] = 5.0
    n_ref.links.loc["FR waste heat utilisation", "p_nom_opt"] = 6.0
    n_ref.links.loc["DE-FR DC", "p_nom_opt"] = 7.0

    module.fix_foreign_investments(
        n,
        n_ref,
        slack=0,
        nom_min=True,
        nom_max=True,
        unfix_virtual_components=True,
    )

    assert n.generators.loc["FR waste heat vent", "p_nom"] == pytest.approx(5.0)
    assert n.generators.loc["FR waste heat vent", "p_nom_extendable"]
    assert n.links.loc["FR waste heat utilisation", "p_nom"] == pytest.approx(6.0)
    assert n.links.loc["FR waste heat utilisation", "p_nom_extendable"]
    assert n.links.loc["DE-FR DC", "p_nom"] == pytest.approx(7.0)
    assert not n.links.loc["DE-FR DC", "p_nom_extendable"]
    module.assert_foreign_investments_fixed(
        n,
        n_ref,
        {
            "nom_min": True,
            "nom_max": True,
            "slack": 0,
            "lines_only": False,
            "unfix_virtual_components": True,
        },
    )

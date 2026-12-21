from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pandas as pd


def load_module():
    module_path = Path("scripts/pypsa-de/build_scenarios.py")
    spec = spec_from_file_location("build_scenarios", module_path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dri_values():
    return pd.DataFrame(
        [[0.20114, 0.49744]],
        index=["DRI_Steel_Share"],
        columns=[2030, 2035],
    )


def test_generated_dri_fraction_preserves_explicit_mapping():
    module = load_module()
    config = {"scenario": {"industry": {"DRI_fraction": {}}}}

    module.set_generated_dri_fraction(config, "scenario", dri_values())

    assert config["scenario"]["industry"]["DRI_fraction"] == {}


def test_generated_dri_fraction_fills_missing_mapping():
    module = load_module()
    config = {"scenario": {"industry": {}}}

    module.set_generated_dri_fraction(config, "scenario", dri_values())

    assert config["scenario"]["industry"]["DRI_fraction"] == {
        2030: 0.2011,
        2035: 0.4974,
    }

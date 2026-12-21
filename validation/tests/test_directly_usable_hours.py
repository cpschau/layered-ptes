"""Direct use requires water at or above the district-heating forward temperature."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _system_validation import directly_usable_hours  # noqa: E402


def test_direct_use_includes_mid_height_and_ignores_empty_layers():
    temperatures = pd.DataFrame(
        [[85, 79, 78], [70, 80, 77], [72, 81, 79], [71, 72, 83]],
        columns=[7.5, 8.0, 16.0],
    )
    volumes = pd.DataFrame([[0, 0, 20], [1e-10, 0, 20], [0, 2, 18], [0.1, 0, 19.9]])
    model, measured = directly_usable_hours(temperatures, 16, volumes, np.array([86, 80, 66]), 80)
    assert model == 0.5
    assert measured == 0.75

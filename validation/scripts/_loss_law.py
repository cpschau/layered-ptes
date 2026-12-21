"""Catalogue loss law for Task 39 and Dronninglund (Appendix B)."""

import numpy as np

DEA_POINTS = [(78.0, 0.08), (56.0, 0.04)]  # degC, K/day
T0_DEA = 34.0
K_DEA = 0.08 / (78.0 - T0_DEA) / 24.0


def cooling_rate(temperature: np.ndarray) -> np.ndarray:
    """Return the catalogue cooling rate in K/h."""
    return K_DEA * np.clip(temperature - T0_DEA, 0.0, None)


def dea_weights(layers: np.ndarray) -> np.ndarray:
    """Scale each layer's energy above the bottom temperature to energy above T0."""
    layers = np.asarray(layers, dtype=float)
    excess = np.clip(layers - T0_DEA, 0, None)
    return np.divide(excess, layers - layers[-1], out=np.zeros_like(layers), where=layers > layers[-1])

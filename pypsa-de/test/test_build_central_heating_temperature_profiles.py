import pandas as pd
import pytest

from scripts.build_central_heating_temperature_profiles.run import (
    map_temperature_dict_to_onshore_regions,
    scale_temperature_to_investment_year,
)


def test_scale_temperature_scalar_preserves_existing_behaviour():
    result = scale_temperature_to_investment_year(
        {"DE": 100.0, "FR": 110.0},
        relative_annual_temperature_reduction=0.01,
        investment_year=2030,
        current_year=2023,
    )

    assert result == pytest.approx({"DE": 100.0 * 0.99**7, "FR": 110.0 * 0.99**7})


def test_scale_temperature_mapping_uses_country_override_and_default():
    result = scale_temperature_to_investment_year(
        {"DE": 100.0, "FR": 110.0},
        relative_annual_temperature_reduction={"default": 0.01, "DE": 0.005},
        investment_year=2030,
        current_year=2023,
    )

    assert result == pytest.approx({"DE": 100.0 * 0.995**7, "FR": 110.0 * 0.99**7})


def test_scale_temperature_mapping_requires_default():
    with pytest.raises(ValueError, match="must contain a 'default'"):
        scale_temperature_to_investment_year(
            {"DE": 100.0},
            relative_annual_temperature_reduction={"DE": 0.005},
            investment_year=2030,
            current_year=2023,
        )


def test_map_temperature_uses_explicit_default_for_missing_country():
    result = map_temperature_dict_to_onshore_regions(
        {"DE": 100.0, "FR": 90.0, "default": 80.0},
        pd.Index(["DE0 0", "FR0 0", "AT0 0"], name="name"),
    )

    assert result.to_series().to_dict() == {
        "DE0 0": 100.0,
        "FR0 0": 90.0,
        "AT0 0": 80.0,
    }


def test_map_temperature_without_default_preserves_mean_fallback():
    result = map_temperature_dict_to_onshore_regions(
        {"DE": 100.0, "FR": 90.0},
        pd.Index(["AT0 0"], name="name"),
    )

    assert result.item() == 95.0


@pytest.mark.parametrize("reduction", [-0.01, 1.01])
def test_scale_temperature_rejects_invalid_country_reduction(reduction):
    with pytest.raises(ValueError, match="between 0 and 1"):
        scale_temperature_to_investment_year(
            {"DE": 100.0},
            relative_annual_temperature_reduction={
                "default": 0.01,
                "DE": reduction,
            },
            investment_year=2030,
            current_year=2023,
        )

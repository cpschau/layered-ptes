import pytest

from scripts._helpers import rename_techs


@pytest.mark.parametrize(
    ("carrier", "expected"),
    [
        ("urban central water pits layer 0", "water pits"),
        ("urban central water pits layer 12", "water pits"),
        ("urban central water pits interlayer", "water pits"),
        ("urban central water pits charger layer 1", "water pits charger"),
        ("urban central water pits discharger layer 3", "water pits discharger"),
        ("urban central ptes layer 2 heat pump", "ptes heat pump"),
    ],
)
def test_rename_techs_groups_layered_ptes_components(carrier, expected):
    assert rename_techs(carrier) == expected


@pytest.mark.parametrize(
    "carrier",
    [
        "water pits",
        "water pits charger",
        "water pits discharger",
        "ptes heat pump",
    ],
)
def test_rename_techs_preserves_aggregate_ptes_components(carrier):
    assert rename_techs(carrier) == carrier


@pytest.mark.parametrize(
    "carrier",
    [
        "water pits charger layer 2 auxiliary",
        "water pits layer 2 backup",
        "ptes layer 4 heat exchanger",
        "ptes layer 4 heat pump backup",
    ],
)
def test_rename_techs_does_not_normalize_other_layered_components(carrier):
    assert rename_techs(carrier) == carrier

"""Tests for the coffee machine Factory pattern example."""

import pytest
from explanations.factory_design_pattern import Coffee, CoffeeMachine


@pytest.mark.parametrize(
    ("coffee_type", "expected"),
    [
        ("Espresso", "Preparing a rich and strong Espresso."),
        ("Latte", "Preparing a smooth and creamy Latte."),
        ("Cappuccino", "Preparing a frothy Cappuccino."),
    ],
)
def test_make_coffee_returns_preparation(coffee_type: str, expected: str) -> None:
    """The factory builds the right coffee for each known name."""
    assert CoffeeMachine().make_coffee(coffee_type) == expected


def test_make_coffee_rejects_unknown_type() -> None:
    """An unknown coffee name raises instead of returning an error string."""
    with pytest.raises(ValueError, match="Mocha"):
        CoffeeMachine().make_coffee("Mocha")


def test_coffee_interface_cannot_be_instantiated() -> None:
    """The abstract product cannot be created directly."""
    with pytest.raises(TypeError):
        Coffee()  # type: ignore[abstract]

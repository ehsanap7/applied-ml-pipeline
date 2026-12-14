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
    assert CoffeeMachine().make_coffee(coffee_type) == expected


def test_make_coffee_rejects_unknown_type() -> None:
    with pytest.raises(ValueError, match="Mocha"):
        CoffeeMachine().make_coffee("Mocha")


def test_coffee_interface_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        Coffee()

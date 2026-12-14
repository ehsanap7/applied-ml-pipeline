"""Factory pattern: a coffee machine creates coffees without the client knowing their classes."""

from abc import ABC, abstractmethod


class Coffee(ABC):
    """Product interface that every coffee implements."""

    @abstractmethod
    def prepare(self) -> str:
        """Return a description of how this coffee is prepared."""


class Espresso(Coffee):
    """Concrete product: espresso."""

    def prepare(self) -> str:
        """Prepare an espresso."""
        return "Preparing a rich and strong Espresso."


class Latte(Coffee):
    """Concrete product: latte."""

    def prepare(self) -> str:
        """Prepare a latte."""
        return "Preparing a smooth and creamy Latte."


class Cappuccino(Coffee):
    """Concrete product: cappuccino."""

    def prepare(self) -> str:
        """Prepare a cappuccino."""
        return "Preparing a frothy Cappuccino."


class CoffeeMachine:
    """Factory that picks the coffee class from its name."""

    def make_coffee(self, coffee_type: str) -> str:
        """Create the requested coffee and return its preparation message."""
        if coffee_type == "Espresso":
            return Espresso().prepare()
        if coffee_type == "Latte":
            return Latte().prepare()
        if coffee_type == "Cappuccino":
            return Cappuccino().prepare()
        raise ValueError(f"Unknown coffee type: {coffee_type!r}")


if __name__ == "__main__":
    machine = CoffeeMachine()
    for name in ("Espresso", "Latte", "Cappuccino"):
        print(machine.make_coffee(name))

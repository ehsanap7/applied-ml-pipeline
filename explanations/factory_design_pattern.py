"""Factory pattern: a coffee machine creates coffees without the client knowing their classes."""

from abc import ABC, abstractmethod


class Coffee(ABC):
    @abstractmethod
    def prepare(self) -> str: ...


class Espresso(Coffee):
    def prepare(self) -> str:
        return "Preparing a rich and strong Espresso."


class Latte(Coffee):
    def prepare(self) -> str:
        return "Preparing a smooth and creamy Latte."


class Cappuccino(Coffee):
    def prepare(self) -> str:
        return "Preparing a frothy Cappuccino."


class CoffeeMachine:
    def make_coffee(self, coffee_type: str) -> str:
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

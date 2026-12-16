"""Template Method pattern: the dinner's course order is fixed, each cuisine fills in the dishes."""

from abc import ABC, abstractmethod


class DiningExperience(ABC):
    def serve_dinner(self) -> None:
        """Template method: fixed order of courses, subclasses only provide each course."""
        self.serve_appetizer()
        self.serve_main_course()
        self.serve_dessert()
        self.serve_beverage()

    @abstractmethod
    def serve_appetizer(self) -> None: ...

    @abstractmethod
    def serve_main_course(self) -> None: ...

    @abstractmethod
    def serve_dessert(self) -> None: ...

    @abstractmethod
    def serve_beverage(self) -> None: ...


class ItalianDinner(DiningExperience):
    def serve_appetizer(self) -> None:
        print("Serving bruschetta as appetizer.")

    def serve_main_course(self) -> None:
        print("Serving pasta as the main course.")

    def serve_dessert(self) -> None:
        print("Serving tiramisu as dessert.")

    def serve_beverage(self) -> None:
        print("Serving wine as the beverage.")


class ChineseDinner(DiningExperience):
    def serve_appetizer(self) -> None:
        print("Serving spring rolls as appetizer.")

    def serve_main_course(self) -> None:
        print("Serving stir-fried noodles as the main course.")

    def serve_dessert(self) -> None:
        print("Serving fortune cookies as dessert.")

    def serve_beverage(self) -> None:
        print("Serving tea as the beverage.")


if __name__ == "__main__":
    print("Italian Dinner:")
    ItalianDinner().serve_dinner()

    print("\nChinese Dinner:")
    ChineseDinner().serve_dinner()

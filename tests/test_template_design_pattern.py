import pytest
from explanations.template_design_pattern import ChineseDinner, DiningExperience, ItalianDinner


def test_italian_dinner_serves_courses_in_order(capsys: pytest.CaptureFixture[str]) -> None:
    ItalianDinner().serve_dinner()
    assert capsys.readouterr().out.splitlines() == [
        "Serving bruschetta as appetizer.",
        "Serving pasta as the main course.",
        "Serving tiramisu as dessert.",
        "Serving wine as the beverage.",
    ]


def test_chinese_dinner_serves_courses_in_order(capsys: pytest.CaptureFixture[str]) -> None:
    ChineseDinner().serve_dinner()
    assert capsys.readouterr().out.splitlines() == [
        "Serving spring rolls as appetizer.",
        "Serving stir-fried noodles as the main course.",
        "Serving fortune cookies as dessert.",
        "Serving tea as the beverage.",
    ]


def test_subclass_missing_a_step_cannot_be_instantiated() -> None:
    class NoDessertDinner(DiningExperience):
        def serve_appetizer(self) -> None: ...
        def serve_main_course(self) -> None: ...
        def serve_beverage(self) -> None: ...

    with pytest.raises(TypeError, match="serve_dessert"):
        NoDessertDinner()

"""Smoke tests for the package entry point."""

import pytest

from applied_ml_pipeline import main


def test_main_prints_greeting(capsys: pytest.CaptureFixture[str]) -> None:
    """The CLI entry point prints its greeting."""
    main()
    assert "applied-ml-pipeline" in capsys.readouterr().out

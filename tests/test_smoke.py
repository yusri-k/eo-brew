"""Smoke tests for the eo_brew package scaffold."""

from types import ModuleType

import eo_brew as eb


def test_import_and_version() -> None:
    assert isinstance(eb.__version__, str)
    assert len(eb.__version__.strip()) > 0


def test_submodules_accessible() -> None:
    for submodule in (eb.io, eb.preprocess, eb.ml):
        assert isinstance(submodule, ModuleType)

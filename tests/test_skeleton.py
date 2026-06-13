"""Smoke tests: the package and its subpackages import cleanly."""

import importlib


def test_package_imports() -> None:
    """The top-level package imports and exposes a version string."""
    toxmod = importlib.import_module("toxmod")
    assert isinstance(toxmod.__version__, str)


def test_subpackages_import() -> None:
    """Every subpackage imports cleanly."""
    for name in (
        "toxmod.config",
        "toxmod.data",
        "toxmod.model",
        "toxmod.eval",
        "toxmod.service",
    ):
        importlib.import_module(name)

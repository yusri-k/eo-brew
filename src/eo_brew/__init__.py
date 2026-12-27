"""Lightweight, cloud-native Python toolkit for remote sensing workflows."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import TYPE_CHECKING

__version__ = "0.1.0"

_SUBMODULES = frozenset({"io", "preprocess", "spectral", "temporal", "spatial", "ml"})

__all__ = [
    "__version__",
    "io",
    "preprocess",
    "spectral",
    "temporal",
    "spatial",
    "ml",
]

if TYPE_CHECKING:
    from eo_brew import io, ml, preprocess, spatial, spectral, temporal


def __getattr__(name: str) -> ModuleType:
    """Lazily import top-level submodules on first attribute access (PEP 562)."""
    if name in _SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    """Return sorted public attributes including lazy submodules."""
    return sorted(set(globals()) | set(__all__))

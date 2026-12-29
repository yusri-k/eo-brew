"""Smoke tests for the eo_brew 6-module architecture and PEP 562 lazy loading."""

from __future__ import annotations

import subprocess
import sys
from types import ModuleType

import pytest

import eo_brew as eb

EXPECTED_EXPORTS: dict[str, set[str]] = {
    "io": {
        "RasterData",
        "read_raster",
        "write_raster",
        "write_cog",
        "is_cog",
        "to_xarray",
        "from_xarray",
        "align_to_reference",
        "align_rasters",
        "clip_raster",
        "mosaic_rasters",
        "stack_rasters",
        "apply_windowed",
    },
    "preprocess": {
        "apply_mask",
        "mask_sentinel2_scl",
        "mask_landsat_qa",
        "scale_reflectance",
        "compute_illumination",
        "topo_correct",
        "normalize_raster",
        "hist_match",
        "speckle_filter",
        "dos_correct",
    },
    "spectral": {
        "band_math",
        "normalized_difference",
        "PCAResult",
        "raster_pca",
        "raster_similarity",
        "spectral_unmix",
    },
    "temporal": {
        "temporal_composite",
        "change_vector_analysis",
        "ThematicChangeResult",
        "thematic_change",
        "interpolate_time_series",
    },
    "spatial": {
        "compute_slope_aspect",
        "focal_stats",
        "zonal_stats",
        "sieve_classes",
        "majority_filter",
        "polygonize_raster",
    },
    "ml": {
        "SampleData",
        "extract_samples",
        "spatial_block_groups",
        "spatial_block_cv",
        "compute_metrics",
        "RasterModel",
        "fit_from_vector",
        "predict_to_raster",
        "ConfusionMatrix",
        "confusion_matrix",
        "plot_confusion_matrix",
        "OlofssonResult",
        "ValidationResult",
        "validate_map",
        "ClusterResult",
        "unsupervised_cluster",
    },
}


def test_import_and_version() -> None:
    assert isinstance(eb.__version__, str)
    assert len(eb.__version__.strip()) > 0


def test_submodules_accessible_and_export_parity() -> None:
    seen: set[str] = set()
    for name, expected in EXPECTED_EXPORTS.items():
        assert name in dir(eb)
        submodule = getattr(eb, name)
        assert isinstance(submodule, ModuleType)
        exported = set(submodule.__all__)
        assert exported == expected
        for symbol in expected:
            assert hasattr(submodule, symbol)
        # Ensure zero duplicate exports across modules
        assert seen.isdisjoint(exported)
        seen |= exported

    assert len(seen) == 56


def test_unknown_root_attribute_raises() -> None:
    with pytest.raises(AttributeError, match="has no attribute"):
        _ = eb.nonexistent_submodule  # type: ignore[attr-defined]


def test_root_import_is_lazy_without_sklearn() -> None:
    """Verify ``import eo_brew`` does not eagerly import scikit-learn or submodules."""
    code = (
        "import sys, eo_brew\n"
        "assert 'sklearn' not in sys.modules, 'sklearn eagerly imported'\n"
        "assert 'eo_brew.ml' not in sys.modules, 'eo_brew.ml eagerly imported'\n"
        "assert 'eo_brew.io' not in sys.modules, 'eo_brew.io eagerly imported'\n"
        "_ = eo_brew.io\n"
        "assert 'eo_brew.io' in sys.modules\n"
        "assert 'sklearn' not in sys.modules, 'io imported sklearn'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

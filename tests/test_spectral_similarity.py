"""Tests for eo_brew.spectral.raster_similarity."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

import eo_brew as eb
from eo_brew.io import is_cog
from eo_brew.spectral.similarity import raster_similarity


def _write_test_raster(
    path: Path,
    data: np.ndarray,
    *,
    nodata: float | int | None = None,
    descriptions: tuple[str, ...] | None = None,
) -> Path:
    count, height, width = data.shape
    profile = {
        "driver": "GTiff",
        "count": count,
        "height": height,
        "width": width,
        "dtype": data.dtype,
        "crs": CRS.from_epsg(32749),
        "transform": from_origin(500_000.0, 9_500_000.0, 10.0, 10.0),
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        if descriptions is not None:
            for idx, desc in enumerate(descriptions, start=1):
                dst.set_band_description(idx, desc)
    return path


def test_hand_computed_metrics_1d_and_2d(tmp_path: Path) -> None:
    """Verify cosine, cosine_distance, and euclidean match hand calculations."""
    # 3-band, 2x2 raster:
    # (0, 0): [1, 0, 0]
    # (0, 1): [0, 1, 0]
    # (1, 0): [-1, 0, 0]
    # (1, 1): [3, 4, 0]
    arr = np.array(
        [
            [[1.0, 0.0], [-1.0, 3.0]],
            [[0.0, 1.0], [0.0, 4.0]],
            [[0.0, 0.0], [0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    in_path = _write_test_raster(tmp_path / "vec3.tif", arr)
    ref_1d = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    # Cosine 1D
    cos_out = raster_similarity(
        in_path, ref_1d, tmp_path / "cos.tif", metric="cosine", cog=False
    )
    with rasterio.open(cos_out) as ds:
        assert ds.count == 1
        assert ds.descriptions == ("similarity_1",)
        got = ds.read(1)
    expected_cos = np.array([[1.0, 0.0], [-1.0, 0.6]], dtype=np.float32)
    np.testing.assert_allclose(got, expected_cos, atol=1e-6)

    # Cosine distance 1D
    dist_out = raster_similarity(
        in_path, ref_1d, tmp_path / "cos_dist.tif", metric="cosine_distance", cog=False
    )
    with rasterio.open(dist_out) as ds:
        got_dist = ds.read(1)
    np.testing.assert_allclose(got_dist, 1.0 - expected_cos, atol=1e-6)

    # Euclidean 2D (K=2 targets)
    refs_2d = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    euc_out = raster_similarity(
        in_path,
        refs_2d,
        tmp_path / "euc.tif",
        metric="euclidean",
        cog=False,
        band_descriptions=("dist_x", "dist_y"),
    )
    with rasterio.open(euc_out) as ds:
        assert ds.count == 2
        assert ds.descriptions == ("dist_x", "dist_y")
        got_euc = ds.read()
    expected_euc_0 = np.array([[0.0, np.sqrt(2.0)], [2.0, np.sqrt(20.0)]])
    expected_euc_1 = np.array([[np.sqrt(2.0), 0.0], [np.sqrt(2.0), np.sqrt(18.0)]])
    np.testing.assert_allclose(got_euc[0], expected_euc_0, atol=1e-5)
    np.testing.assert_allclose(got_euc[1], expected_euc_1, atol=1e-5)


def test_high_band_embedding_cog_and_windowing(tmp_path: Path) -> None:
    """Verify 64-band synthetic GeoFM embedding parity, windowing, and COG output."""
    rng = np.random.default_rng(7)
    data = rng.normal(size=(64, 40, 36)).astype(np.float32)
    in_path = _write_test_raster(tmp_path / "emb64.tif", data)
    refs = rng.normal(size=(3, 64)).astype(np.float32)

    out_path = raster_similarity(
        in_path,
        refs,
        tmp_path / "emb_sim_cog.tif",
        metric="cosine",
        window_size=16,
        cog=True,
        blocksize=256,
    )
    assert out_path == tmp_path / "emb_sim_cog.tif"
    assert is_cog(out_path) is True

    with rasterio.open(out_path) as ds:
        assert ds.count == 3
        assert ds.descriptions == ("similarity_1", "similarity_2", "similarity_3")
        got = ds.read()

    # Exact float64 reference
    flat = data.astype(np.float64).reshape(64, -1)
    r64 = refs.astype(np.float64)
    expected = (r64 @ flat) / (
        np.linalg.norm(r64, axis=1)[:, None] * np.linalg.norm(flat, axis=0)[None, :]
    )
    expected = np.clip(expected, -1.0, 1.0).reshape(3, 40, 36)
    np.testing.assert_allclose(got, expected, atol=1e-6)
    assert float(np.nanmin(got)) >= -1.0
    assert float(np.nanmax(got)) <= 1.0


def test_bands_subset_and_nodata_propagation(tmp_path: Path) -> None:
    """Verify 1-based band subsetting and NaN/sentinel nodata propagation."""
    data = np.ones((5, 4, 4), dtype=np.float32)
    # Put different values in bands 2 and 4 (1-based)
    data[1] = 3.0
    data[3] = 4.0
    # Sentinel nodata pixel at (0, 0)
    data[:, 0, 0] = -9999.0
    in_path = _write_test_raster(tmp_path / "sub.tif", data, nodata=-9999.0)

    out_path = raster_similarity(
        in_path,
        [3.0, 4.0],
        tmp_path / "sub_sim.tif",
        metric="cosine",
        bands=[2, 4],
        cog=False,
    )
    with rasterio.open(out_path) as ds:
        got = ds.read(1)
    assert np.isnan(got[0, 0])
    np.testing.assert_allclose(got[1:, :], 1.0, atol=1e-6)

    # Also test NaN nodata input
    nan_data = np.ones((3, 3, 3), dtype=np.float32)
    nan_data[1, 2, 1] = np.nan
    nan_path = _write_test_raster(tmp_path / "nan_in.tif", nan_data, nodata=np.nan)
    nan_out = raster_similarity(
        nan_path, [1.0, 1.0, 1.0], tmp_path / "nan_out.tif", cog=False
    )
    with rasterio.open(nan_out) as ds:
        got_nan = ds.read(1)
    assert np.isnan(got_nan[2, 1])
    assert np.isfinite(got_nan[0, 0])


def test_zero_norm_pixel_and_reference_no_warning(tmp_path: Path) -> None:
    """Zero-norm pixel or reference vectors yield NaN without runtime warnings."""
    data = np.array(
        [
            [[1.0, 0.0], [0.0, 2.0]],
            [[0.0, 0.0], [0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    in_path = _write_test_raster(tmp_path / "zeros.tif", data)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_path = raster_similarity(
            in_path,
            [[1.0, 0.0], [0.0, 0.0]],
            tmp_path / "zero_sim.tif",
            metric="cosine",
            cog=False,
        )
    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warns == []

    with rasterio.open(out_path) as ds:
        got = ds.read()
    # Target 0 ([1, 0]) vs zero pixel (0, 1) and (1, 0) -> NaN
    assert np.isnan(got[0, 0, 1])
    assert np.isnan(got[0, 1, 0])
    np.testing.assert_allclose(got[0, 0, 0], 1.0, atol=1e-6)
    np.testing.assert_allclose(got[0, 1, 1], 1.0, atol=1e-6)
    # Target 1 ([0, 0]) -> all NaN
    assert np.all(np.isnan(got[1]))


def test_raster_similarity_validation_errors(tmp_path: Path) -> None:
    """Verify clear ValueError messages for invalid inputs."""
    in_path = _write_test_raster(
        tmp_path / "valid.tif", np.ones((3, 4, 4), dtype=np.float32)
    )
    out = tmp_path / "err.tif"

    with pytest.raises(ValueError, match="Unsupported metric"):
        raster_similarity(in_path, [1, 2, 3], out, metric="manhattan")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="1D.*2D"):
        raster_similarity(in_path, np.array(1.0), out)

    with pytest.raises(ValueError, match="1D.*2D"):
        raster_similarity(in_path, np.ones((1, 2, 3)), out)

    with pytest.raises(ValueError, match="non-empty"):
        raster_similarity(in_path, [], out)

    with pytest.raises(ValueError, match="finite"):
        raster_similarity(in_path, [1.0, np.nan, 0.0], out)

    with pytest.raises(ValueError, match="finite"):
        raster_similarity(in_path, [1.0, np.inf, 0.0], out)

    with pytest.raises(ValueError, match="does not match"):
        raster_similarity(in_path, [1.0, 2.0], out)

    with pytest.raises(ValueError, match="out of bounds"):
        raster_similarity(in_path, [1.0, 2.0], out, bands=[1, 4])

    assert "raster_similarity" in eb.spectral.__all__

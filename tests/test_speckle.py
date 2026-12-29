"""Tests for eo_brew.preprocess.speckle_filter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

import eo_brew as eb
from eo_brew.io import is_cog
from eo_brew.preprocess.speckle import speckle_filter


def _write_sar_tif(
    path: Path,
    data: np.ndarray,
    *,
    nodata: float | None = np.nan,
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


@pytest.mark.parametrize("method", ["lee", "frost"])
def test_speckle_variance_reduction_and_cog(tmp_path: Path, method: str) -> None:
    """Both Lee and Frost substantially reduce multiplicative speckle variance."""
    rng = np.random.default_rng(42)
    # Gamma(shape=4.4) mimics ENL=4.4 linear SAR intensity around mean 0.25
    clean = 0.25
    noisy = (rng.gamma(shape=4.4, scale=clean / 4.4, size=(1, 64, 64))).astype(
        np.float32
    )
    in_path = _write_sar_tif(tmp_path / "sar.tif", noisy, descriptions=("VV",))
    out_path = speckle_filter(
        in_path,
        tmp_path / f"sar_{method}_cog.tif",
        method=method,  # type: ignore[arg-type]
        size=5,
        enl=4.4,
        cog=True,
        blocksize=256,
    )
    assert is_cog(out_path) is True
    with rasterio.open(out_path) as ds:
        assert ds.descriptions == ("VV",)
        filtered = ds.read(1)

    assert np.var(filtered) < np.var(noisy[0]) * 0.4
    assert abs(float(np.mean(filtered)) - clean) < 0.03


@pytest.mark.parametrize("method", ["lee", "frost"])
def test_step_edge_preservation(tmp_path: Path, method: str) -> None:
    """High-contrast step edge remains sharp compared to a uniform box blur."""
    arr = np.full((1, 40, 40), 0.1, dtype=np.float32)
    arr[0, :, 20:] = 10.0
    in_path = _write_sar_tif(tmp_path / "edge.tif", arr)
    out_path = speckle_filter(
        in_path,
        tmp_path / f"edge_{method}.tif",
        method=method,  # type: ignore[arg-type]
        size=5,
        cog=False,
    )
    with rasterio.open(out_path) as ds:
        got = ds.read(1)

    # Uniform 5x5 box blur across the step edge gives 4.06 (col 19) and 6.04 (col 20).
    # Adaptive Lee (ENL=4.4 -> ~8.13) and Frost (damping=2.0 -> ~7.39) stay sharper.
    box_left = (3 * 0.1 + 2 * 10.0) / 5.0
    box_right = (2 * 0.1 + 3 * 10.0) / 5.0
    assert float(np.mean(got[:, 19])) < box_left - 1.0
    assert float(np.mean(got[:, 20])) > box_right + 1.0


def test_db_scale_matches_linear_conversion(tmp_path: Path) -> None:
    """Filtering with scale='db' matches converting to linear, filtering, and back."""
    rng = np.random.default_rng(7)
    lin = rng.gamma(shape=4.4, scale=0.1 / 4.4, size=(1, 32, 32)).astype(np.float32)
    lin = np.maximum(lin, 1e-6)
    db = (10.0 * np.log10(lin)).astype(np.float32)

    lin_in = _write_sar_tif(tmp_path / "lin.tif", lin)
    db_in = _write_sar_tif(tmp_path / "db.tif", db)

    lin_out = speckle_filter(lin_in, tmp_path / "lin_f.tif", scale="linear", cog=False)
    db_out = speckle_filter(db_in, tmp_path / "db_f.tif", scale="db", cog=False)

    with rasterio.open(lin_out) as ds_l, rasterio.open(db_out) as ds_d:
        expected_db = 10.0 * np.log10(np.maximum(ds_l.read(1), 1e-12))
        got_db = ds_d.read(1)
    np.testing.assert_allclose(got_db, expected_db, atol=1e-4)


def test_nan_borders_do_not_bleed(tmp_path: Path) -> None:
    """NaN coastline/nodata pixels stay NaN and do not bleed into valid neighbors."""
    arr = np.full((1, 24, 24), 2.0, dtype=np.float32)
    arr[0, :6, :] = np.nan
    arr[0, 12, 12] = np.nan
    in_path = _write_sar_tif(tmp_path / "nan.tif", arr, nodata=np.nan)
    out_path = speckle_filter(in_path, tmp_path / "nan_f.tif", size=5, cog=False)

    with rasterio.open(out_path) as ds:
        got = ds.read(1)

    assert np.all(np.isnan(got[:6, :]))
    assert np.isnan(got[12, 12])
    assert np.all(np.isfinite(got[6:, :][np.isfinite(arr[0, 6:, :])]))
    np.testing.assert_allclose(got[6, 10], 2.0, atol=1e-5)


def test_zero_seams_across_multi_tile_windows(tmp_path: Path) -> None:
    """Small window_size produces bit-identical output to single-window filtering."""
    rng = np.random.default_rng(123)
    arr = rng.gamma(shape=4.4, scale=0.3 / 4.4, size=(2, 40, 38)).astype(np.float32)
    in_path = _write_sar_tif(tmp_path / "tiled.tif", arr)

    for method in ("lee", "frost"):
        full_out = speckle_filter(
            in_path,
            tmp_path / f"full_{method}.tif",
            method=method,
            size=5,
            window_size=None,
            cog=False,
        )
        tiled_out = speckle_filter(
            in_path,
            tmp_path / f"tiled_{method}.tif",
            method=method,
            size=5,
            window_size=13,
            cog=False,
        )
        with rasterio.open(full_out) as df, rasterio.open(tiled_out) as dt:
            np.testing.assert_allclose(df.read(), dt.read(), atol=1e-6)


def test_speckle_validation_errors(tmp_path: Path) -> None:
    in_path = _write_sar_tif(tmp_path / "v.tif", np.ones((1, 8, 8), dtype=np.float32))
    out = tmp_path / "out.tif"

    with pytest.raises(ValueError, match="method"):
        speckle_filter(in_path, out, method="kuan")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="odd integer >= 3"):
        speckle_filter(in_path, out, size=4)
    with pytest.raises(ValueError, match="odd integer >= 3"):
        speckle_filter(in_path, out, size=1)
    with pytest.raises(ValueError, match="odd integer >= 3"):
        speckle_filter(in_path, out, size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="scale"):
        speckle_filter(in_path, out, scale="amplitude")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="enl"):
        speckle_filter(in_path, out, enl=0.0)
    with pytest.raises(ValueError, match="damping"):
        speckle_filter(in_path, out, damping=-1.0)

    assert "speckle_filter" in eb.preprocess.__all__

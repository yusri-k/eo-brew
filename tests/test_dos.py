"""Tests for eo_brew.preprocess.dos_correct."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

import eo_brew as eb
from eo_brew.io import is_cog
from eo_brew.preprocess.dos import dos_correct


def _write_tif(
    path: Path,
    data: np.ndarray,
    *,
    nodata: float | None = None,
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


def test_percentile_haze_removal_and_cog(tmp_path: Path) -> None:
    """Hand-computed percentile subtraction matches expected output and writes COG."""
    # Band 1: 1..100 + haze 10; Band 2: 1..100 + haze 20
    base = np.arange(1, 101, dtype=np.float32).reshape(10, 10)
    data = np.stack([base + 10.0, base + 20.0], axis=0)
    in_path = _write_tif(tmp_path / "hazy.tif", data, descriptions=("B2", "B3"))

    p1 = float(np.percentile(data[0], 1.0))
    p2 = float(np.percentile(data[1], 1.0))

    out_path = dos_correct(
        in_path,
        tmp_path / "dos_cog.tif",
        percentile=1.0,
        clip_min=0.0,
        cog=True,
        blocksize=256,
    )
    assert is_cog(out_path) is True
    with rasterio.open(out_path) as ds:
        assert ds.descriptions == ("B2", "B3")
        got = ds.read()

    np.testing.assert_allclose(got[0], np.maximum(data[0] - p1, 0.0), atol=1e-5)
    np.testing.assert_allclose(got[1], np.maximum(data[1] - p2, 0.0), atol=1e-5)


def test_dark_values_override_offset_and_clip_none(tmp_path: Path) -> None:
    """Verify dark_values override, path_radiance_offset, and clip_min=None."""
    data = np.array([[[5.0, 15.0], [25.0, 35.0]]], dtype=np.float32)
    in_path = _write_tif(tmp_path / "dv.tif", data)

    out_clipped = dos_correct(
        in_path,
        tmp_path / "clipped.tif",
        dark_values=[12.0],
        path_radiance_offset=2.0,
        clip_min=0.0,
        cog=False,
    )
    out_unclipped = dos_correct(
        in_path,
        tmp_path / "unclipped.tif",
        dark_values=[12.0],
        path_radiance_offset=2.0,
        clip_min=None,
        cog=False,
    )
    with rasterio.open(out_clipped) as dc, rasterio.open(out_unclipped) as du:
        np.testing.assert_allclose(
            dc.read(1), np.array([[0.0, 5.0], [15.0, 25.0]]), atol=1e-6
        )
        np.testing.assert_allclose(
            du.read(1), np.array([[-5.0, 5.0], [15.0, 25.0]]), atol=1e-6
        )


def test_zero_seams_and_strided_sampling(tmp_path: Path) -> None:
    """Global dark value gives identical results across small window_size tiles."""
    rng = np.random.default_rng(11)
    # Left half darker than right half — per-tile DOS would create a hard seam
    data = np.zeros((2, 32, 32), dtype=np.float32)
    data[:, :, :16] = rng.uniform(0.05, 0.2, size=(2, 32, 16))
    data[:, :, 16:] = rng.uniform(0.4, 0.8, size=(2, 32, 16))
    in_path = _write_tif(tmp_path / "seam.tif", data)

    full_out = dos_correct(in_path, tmp_path / "full.tif", window_size=None, cog=False)
    tiled_out = dos_correct(in_path, tmp_path / "tiled.tif", window_size=8, cog=False)
    strided_out = dos_correct(
        in_path,
        tmp_path / "strided.tif",
        max_sample_pixels=100,
        window_size=8,
        cog=False,
    )

    with (
        rasterio.open(full_out) as df,
        rasterio.open(tiled_out) as dt,
        rasterio.open(strided_out) as ds,
    ):
        np.testing.assert_allclose(df.read(), dt.read(), atol=1e-6)
        # Strided estimate should still be very close to exact global DOS
        np.testing.assert_allclose(df.read(), ds.read(), atol=0.05)


def test_nan_preservation_and_band_subset(tmp_path: Path) -> None:
    """Preserve NaN/sentinel nodata independently per band and subset bands."""
    data = np.full((3, 4, 4), 10.0, dtype=np.float32)
    data[1, 0, 0] = -9999.0
    data[2, 3, 3] = -9999.0
    in_path = _write_tif(
        tmp_path / "nd.tif", data, nodata=-9999.0, descriptions=("B1", "B2", "B3")
    )

    out_path = dos_correct(
        in_path,
        tmp_path / "nd_out.tif",
        bands=[2, 3],
        dark_values=[3.0, 4.0],
        cog=False,
    )
    with rasterio.open(out_path) as ds:
        assert ds.count == 2
        assert ds.descriptions == ("B2", "B3")
        got = ds.read()

    assert np.isnan(got[0, 0, 0])
    assert np.isfinite(got[1, 0, 0])
    assert np.isnan(got[1, 3, 3])
    np.testing.assert_allclose(got[0, 1, 1], 7.0, atol=1e-6)
    np.testing.assert_allclose(got[1, 1, 1], 6.0, atol=1e-6)


def test_dos_validation_and_all_nodata_error(tmp_path: Path) -> None:
    in_path = _write_tif(tmp_path / "v.tif", np.ones((2, 4, 4), dtype=np.float32))
    all_nd = _write_tif(
        tmp_path / "all_nd.tif",
        np.full((1, 4, 4), np.nan, dtype=np.float32),
        nodata=np.nan,
    )
    out = tmp_path / "out.tif"

    with pytest.raises(ValueError, match="percentile"):
        dos_correct(in_path, out, percentile=100.0)
    with pytest.raises(ValueError, match="percentile"):
        dos_correct(in_path, out, percentile=-1.0)
    with pytest.raises(ValueError, match="max_sample_pixels"):
        dos_correct(in_path, out, max_sample_pixels=0)
    with pytest.raises(ValueError, match="dark_values"):
        dos_correct(in_path, out, dark_values=[1.0])
    with pytest.raises(ValueError, match="finite"):
        dos_correct(in_path, out, dark_values=[1.0, np.nan])
    with pytest.raises(ValueError, match="zero valid"):
        dos_correct(all_nd, out)

    assert "dos_correct" in eb.preprocess.__all__

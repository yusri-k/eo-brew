"""Tests for eo_brew.temporal.interpolate_time_series."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

import eo_brew as eb
from eo_brew.io import is_cog
from eo_brew.temporal.interpolate import interpolate_time_series


def _write_scene(
    path: Path,
    data: np.ndarray,
    *,
    origin_x: float = 500_000.0,
    res: float = 10.0,
    nodata: float | None = np.nan,
) -> Path:
    count, height, width = data.shape
    profile = {
        "driver": "GTiff",
        "count": count,
        "height": height,
        "width": width,
        "dtype": data.dtype,
        "crs": CRS.from_epsg(32749),
        "transform": from_origin(origin_x, 9_500_000.0, res, res),
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
    return path


def test_irregular_spacing_linear_nearest_pchip(tmp_path: Path) -> None:
    """Verify linear, nearest, and pchip interpolation on irregular dates."""
    # Dates: day 0, 10, 30, 40 (values at (0,0): [0, NaN, 30, 40])
    dates = ["2024-01-01", "2024-01-11", "2024-01-31", "2024-02-10"]
    vals = [0.0, np.nan, 30.0, 40.0]
    paths = [
        _write_scene(tmp_path / f"t{i}.tif", np.full((1, 2, 2), v, dtype=np.float32))
        for i, v in enumerate(vals)
    ]

    for method in ("linear", "nearest", "pchip"):
        out = interpolate_time_series(
            paths,
            dates,
            tmp_path / f"out_{method}.tif",
            method=method,  # type: ignore[arg-type]
            cog=True,
            blocksize=256,
        )
        assert is_cog(out) is True
        with rasterio.open(out) as ds:
            assert ds.count == 4
            assert ds.descriptions == (
                "2024-01-01_b1",
                "2024-01-11_b1",
                "2024-01-31_b1",
                "2024-02-10_b1",
            )
            got = ds.read()

        # Valid observations preserved verbatim
        np.testing.assert_allclose(got[0, 0, 0], 0.0, atol=1e-5)
        np.testing.assert_allclose(got[2, 0, 0], 30.0, atol=1e-5)
        np.testing.assert_allclose(got[3, 0, 0], 40.0, atol=1e-5)

        if method == "linear":
            np.testing.assert_allclose(got[1, 0, 0], 10.0, atol=1e-5)
        elif method == "nearest":
            # Day 10 is closer to day 0 (dist 10) than day 30 (dist 20)
            np.testing.assert_allclose(got[1, 0, 0], 0.0, atol=1e-5)
        else:
            # Collinear points -> PCHIP equals 10.0
            np.testing.assert_allclose(got[1, 0, 0], 10.0, atol=1e-4)


def test_max_gap_and_extrapolate(tmp_path: Path) -> None:
    """Verify max_gap blocks long gaps and extrapolate controls edge filling."""
    dates = [0, 5, 25, 30]
    arrs = [
        np.array([[[np.nan]]], dtype=np.float32),  # leading edge missing
        np.array([[[10.0]]], dtype=np.float32),
        np.array([[[30.0]]], dtype=np.float32),
        np.array([[[np.nan]]], dtype=np.float32),  # trailing edge missing
    ]
    paths = [_write_scene(tmp_path / f"g{i}.tif", a) for i, a in enumerate(arrs)]

    no_ext = interpolate_time_series(
        paths, dates, tmp_path / "no_ext.tif", extrapolate=False, cog=False
    )
    with rasterio.open(no_ext) as ds:
        g0 = ds.read()[:, 0, 0]
    assert np.isnan(g0[0])
    assert np.isnan(g0[3])

    ext_ok = interpolate_time_series(
        paths, dates, tmp_path / "ext_ok.tif", extrapolate=True, max_gap=5.0, cog=False
    )
    with rasterio.open(ext_ok) as ds:
        g1 = ds.read()[:, 0, 0]
    np.testing.assert_allclose(g1[0], 5.0, atol=1e-5)
    np.testing.assert_allclose(g1[3], 35.0, atol=1e-5)

    ext_blocked = interpolate_time_series(
        paths,
        dates,
        tmp_path / "ext_block.tif",
        extrapolate=True,
        max_gap=4.0,
        cog=False,
    )
    with rasterio.open(ext_blocked) as ds:
        g2 = ds.read()[:, 0, 0]
    assert np.isnan(g2[0])
    assert np.isnan(g2[3])

    # Interior gap of 20 blocked by max_gap=10
    dates_in = [0, 10, 20]
    paths_in = [
        _write_scene(tmp_path / "in0.tif", np.array([[[0.0]]], dtype=np.float32)),
        _write_scene(tmp_path / "in1.tif", np.array([[[np.nan]]], dtype=np.float32)),
        _write_scene(tmp_path / "in2.tif", np.array([[[20.0]]], dtype=np.float32)),
    ]
    blocked_in = interpolate_time_series(
        paths_in, dates_in, tmp_path / "blocked_in.tif", max_gap=10.0, cog=False
    )
    with rasterio.open(blocked_in) as ds:
        assert np.isnan(ds.read(2)[0, 0])


def test_zero_one_two_valid_points_and_nodata_ignore(tmp_path: Path) -> None:
    """Handle 0/1/2 valid observations cleanly with nodata_mode='ignore'."""
    # Pixel (0, 0): 0 valid -> all NaN
    # Pixel (0, 1): 1 valid -> only date 1 stays 7.0
    # Pixel (1, 0): 2 valid -> linear/pchip both interpolate cleanly
    # Pixel (1, 1): cloud on date 1 only -> date 0 and 2 untouched, date 1 filled
    t0 = np.array([[[np.nan, np.nan], [0.0, 10.0]]], dtype=np.float32)
    t1 = np.array([[[np.nan, 7.0], [np.nan, np.nan]]], dtype=np.float32)
    t2 = np.array([[[np.nan, np.nan], [20.0, 30.0]]], dtype=np.float32)
    paths = [
        _write_scene(tmp_path / f"e{i}.tif", a) for i, a in enumerate([t0, t1, t2])
    ]
    out = interpolate_time_series(
        paths,
        [date(2024, 1, 1), date(2024, 1, 11), date(2024, 1, 21)],
        tmp_path / "edge.tif",
        method="pchip",
        cog=False,
    )
    with rasterio.open(out) as ds:
        got = ds.read()

    assert np.all(np.isnan(got[:, 0, 0]))
    assert np.isnan(got[0, 0, 1])
    np.testing.assert_allclose(got[1, 0, 1], 7.0, atol=1e-5)
    assert np.isnan(got[2, 0, 1])
    np.testing.assert_allclose(got[1, 1, 0], 10.0, atol=1e-5)
    np.testing.assert_allclose(got[1, 1, 1], 20.0, atol=1e-5)


def test_multiband_ordering_and_align(tmp_path: Path) -> None:
    """Multi-band stacking preserves (t, b) ordering and aligns shifted grids."""
    p0 = _write_scene(
        tmp_path / "m0.tif",
        np.stack([np.full((4, 4), 1.0), np.full((4, 4), 10.0)]).astype(np.float32),
    )
    p1 = _write_scene(
        tmp_path / "m1.tif",
        np.stack([np.full((4, 4), np.nan), np.full((4, 4), np.nan)]).astype(np.float32),
        origin_x=500_005.0,
    )
    p2 = _write_scene(
        tmp_path / "m2.tif",
        np.stack([np.full((4, 4), 3.0), np.full((4, 4), 30.0)]).astype(np.float32),
    )

    out = interpolate_time_series(
        [p0, p1, p2],
        [0, 1, 2],
        tmp_path / "aligned.tif",
        align=True,
        cog=False,
    )
    with rasterio.open(out) as ds:
        assert ds.count == 6
        assert ds.descriptions == ("0_b1", "0_b2", "1_b1", "1_b2", "2_b1", "2_b2")
        got = ds.read()

    np.testing.assert_allclose(got[2, 1, 1], 2.0, atol=1e-5)
    np.testing.assert_allclose(got[3, 1, 1], 20.0, atol=1e-5)


def test_interpolate_validation_errors(tmp_path: Path) -> None:
    p0 = _write_scene(tmp_path / "v0.tif", np.ones((1, 2, 2), dtype=np.float32))
    p1 = _write_scene(tmp_path / "v1.tif", np.ones((1, 2, 2), dtype=np.float32))
    out = tmp_path / "out.tif"

    with pytest.raises(ValueError, match="method"):
        interpolate_time_series([p0, p1], [0, 1], out, method="cubic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least 2"):
        interpolate_time_series([p0], [0], out)
    with pytest.raises(ValueError, match="must match"):
        interpolate_time_series([p0, p1], [0, 1, 2], out)
    with pytest.raises(ValueError, match="strictly increasing"):
        interpolate_time_series([p0, p1], [10, 10], out)
    with pytest.raises(ValueError, match="strictly increasing"):
        interpolate_time_series([p0, p1], ["2024-02-01", "2024-01-01"], out)
    with pytest.raises(ValueError, match="max_gap"):
        interpolate_time_series([p0, p1], [0, 1], out, max_gap=0.0)

    assert "interpolate_time_series" in eb.temporal.__all__

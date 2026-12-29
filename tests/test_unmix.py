"""Tests for eo_brew.spectral.spectral_unmix."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

import eo_brew as eb
from eo_brew.io import is_cog
from eo_brew.spectral.unmix import spectral_unmix


def _write_tif(
    path: Path,
    data: np.ndarray,
    *,
    nodata: float | None = None,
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
    return path


def test_pure_and_mixed_pixel_recovery_and_cog(tmp_path: Path) -> None:
    """Recover exact pure and mixed endmember fractions with NNLS and FCLS."""
    # 3 orthogonal-ish endmembers across 4 bands
    endmembers = np.array(
        [
            [0.8, 0.1, 0.1, 0.05],  # veg
            [0.1, 0.7, 0.2, 0.1],  # soil
            [0.05, 0.05, 0.1, 0.8],  # water
        ],
        dtype=np.float64,
    )
    # 2x2 image of known fractions
    fracs = np.array(
        [
            [[1.0, 0.0], [0.5, 0.2]],  # veg
            [[0.0, 1.0], [0.5, 0.3]],  # soil
            [[0.0, 0.0], [0.0, 0.5]],  # water
        ],
        dtype=np.float64,
    )
    cube = np.einsum("kb,khw->bhw", endmembers, fracs).astype(np.float32)
    in_path = _write_tif(tmp_path / "mix.tif", cube)

    out_path = spectral_unmix(
        in_path,
        endmembers,
        tmp_path / "unmix_cog.tif",
        endmember_names=("veg", "soil", "water"),
        sum_to_one=True,
        include_rmse=True,
        cog=True,
        blocksize=256,
    )
    assert is_cog(out_path) is True
    with rasterio.open(out_path) as ds:
        assert ds.count == 4
        assert ds.descriptions == ("veg", "soil", "water", "rmse")
        got = ds.read()

    np.testing.assert_allclose(got[:3], fracs, atol=1e-4)
    np.testing.assert_allclose(np.sum(got[:3], axis=0), 1.0, atol=1e-4)
    np.testing.assert_allclose(got[3], 0.0, atol=1e-4)


def test_fcls_vs_nnls_and_missing_endmember_rmse(tmp_path: Path) -> None:
    """Missing endmember raises RMSE; FCLS pushes sum(f) close to 1.0."""
    endmembers = np.array(
        [
            [0.8, 0.1, 0.1, 0.05],
            [0.1, 0.7, 0.2, 0.1],
            [0.05, 0.05, 0.1, 0.8],
        ],
        dtype=np.float64,
    )
    # Scaled spectrum whose true fractions sum to 0.5 (not 1.0)
    y = 0.25 * endmembers[0] + 0.25 * endmembers[1]
    # Second pixel includes missing 3rd endmember
    y_miss = 0.4 * endmembers[0] + 0.6 * endmembers[2]
    cube = np.zeros((4, 1, 2), dtype=np.float32)
    cube[:, 0, 0] = y
    cube[:, 0, 1] = y_miss
    in_path = _write_tif(tmp_path / "sub.tif", cube)

    nnls_out = spectral_unmix(
        in_path,
        endmembers[:2],
        tmp_path / "nnls.tif",
        sum_to_one=False,
        include_rmse=True,
        cog=False,
    )
    fcls_out = spectral_unmix(
        in_path,
        endmembers[:2],
        tmp_path / "fcls.tif",
        sum_to_one=True,
        sum_to_one_weight=20.0,
        include_rmse=True,
        cog=False,
    )

    with rasterio.open(nnls_out) as dn, rasterio.open(fcls_out) as df:
        assert dn.descriptions == ("endmember_1", "endmember_2", "rmse")
        gn = dn.read()
        gf = df.read()

    # NNLS recovers exact sum=0.5 on pixel 0 with ~0 RMSE
    np.testing.assert_allclose(np.sum(gn[:2, 0, 0]), 0.5, atol=1e-4)
    assert gn[2, 0, 0] < 1e-4
    # Missing endmember on pixel 1 yields noticeably higher RMSE
    assert gn[2, 0, 1] > 0.1
    # FCLS pushes sum close to 1.0 on pixel 0
    assert abs(float(np.sum(gf[:2, 0, 0])) - 1.0) < 0.05


def test_bands_subset_and_nodata_handling(tmp_path: Path) -> None:
    """Verify 1-based band subsetting and NaN/sentinel nodata propagation."""
    endmembers = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    cube = np.zeros((4, 2, 2), dtype=np.float32)
    # Bands 2 and 4 (1-based) carry signal
    cube[1] = 0.7
    cube[3] = 0.3
    cube[:, 0, 0] = -9999.0
    in_path = _write_tif(tmp_path / "nd.tif", cube, nodata=-9999.0)

    out_path = spectral_unmix(
        in_path,
        endmembers,
        tmp_path / "nd_out.tif",
        bands=[2, 4],
        cog=False,
    )
    with rasterio.open(out_path) as ds:
        got = ds.read()

    assert np.all(np.isnan(got[:, 0, 0]))
    np.testing.assert_allclose(got[0, 1, 1], 0.7, atol=1e-5)
    np.testing.assert_allclose(got[1, 1, 1], 0.3, atol=1e-5)


def test_unmix_validation_and_underdetermined_warning(tmp_path: Path) -> None:
    in_path = _write_tif(tmp_path / "v.tif", np.ones((2, 2, 2), dtype=np.float32))
    out = tmp_path / "out.tif"

    with pytest.raises(ValueError, match="2D"):
        spectral_unmix(in_path, [1.0, 2.0], out)
    with pytest.raises(ValueError, match="K >= 1"):
        spectral_unmix(in_path, np.empty((0, 2)), out)
    with pytest.raises(ValueError, match="finite"):
        spectral_unmix(in_path, [[1.0, np.nan]], out)
    with pytest.raises(ValueError, match="sum_to_one_weight"):
        spectral_unmix(in_path, [[1.0, 0.0]], out, sum_to_one_weight=0.0)
    with pytest.raises(ValueError, match="does not match"):
        spectral_unmix(in_path, [[1.0, 0.0, 0.0]], out)
    with pytest.raises(ValueError, match="endmember_names"):
        spectral_unmix(in_path, [[1.0, 0.0]], out, endmember_names=["a", "b"])

    with pytest.warns(UserWarning, match="underdetermined"):
        spectral_unmix(
            in_path,
            [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
            tmp_path / "under.tif",
            cog=False,
        )

    assert "spectral_unmix" in eb.spectral.__all__

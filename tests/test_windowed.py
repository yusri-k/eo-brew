"""Unit tests for eo_brew.io.windowed.apply_windowed."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from scipy.ndimage import uniform_filter

import eo_brew as eb
from eo_brew.io import apply_windowed, is_cog, read_raster


def _write_tif(
    path: Path,
    arr: np.ndarray,
    *,
    crs: CRS | None = None,
    origin_x: float = 400_000.0,
    origin_y: float = 9_200_000.0,
    res: float = 10.0,
    nodata: int | float | None = None,
    tiled: bool = False,
    blocksize: int = 16,
    descriptions: tuple[str, ...] | None = None,
    scales: tuple[float, ...] | None = None,
    offsets: tuple[float, ...] | None = None,
) -> Path:
    data = arr[np.newaxis, :, :] if arr.ndim == 2 else arr
    profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": int(data.shape[1]),
        "width": int(data.shape[2]),
        "count": int(data.shape[0]),
        "dtype": str(data.dtype),
        "crs": crs if crs is not None else CRS.from_epsg(32749),
        "transform": from_origin(origin_x, origin_y, res, res),
        "nodata": nodata,
    }
    if tiled:
        profile.update(tiled=True, blockxsize=blocksize, blockysize=blocksize)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        if descriptions is not None:
            for idx, desc in enumerate(descriptions, start=1):
                dst.set_band_description(idx, desc)
        if scales is not None:
            dst.scales = scales
        if offsets is not None:
            dst.offsets = offsets
    return path


def test_parity_whole_array_no_overlap(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    arr = rng.normal(10.0, 2.0, size=(3, 37, 41)).astype(np.float32)
    src = _write_tif(tmp_path / "src.tif", arr, nodata=-9999.0)
    out = tmp_path / "out.tif"

    def fn(x: np.ndarray, scale: float) -> np.ndarray:
        return (x[0] * 2.0 - x[1] + x[2]) * scale

    ret = apply_windowed(
        src,
        out,
        fn,
        window_size=(12, 15),
        overlap=0,
        func_kwargs={"scale": 0.5},
        band_descriptions=["result"],
        cog=True,
    )
    assert ret == out
    assert is_cog(out)
    res = read_raster(out)
    expected = fn(arr, 0.5)[np.newaxis, :, :]
    np.testing.assert_allclose(res.data, expected, rtol=1e-6, atol=1e-6)
    assert res.descriptions == ("result",)


def test_parity_whole_array_with_halo_and_non_multiple_dims(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    arr = rng.uniform(0.0, 1.0, size=(2, 29, 31)).astype(np.float32)
    src = _write_tif(tmp_path / "src.tif", arr)
    out = tmp_path / "smooth.tif"

    def smooth(x: np.ndarray) -> np.ndarray:
        return uniform_filter(x, size=(1, 5, 5), mode="mirror")

    apply_windowed(
        src,
        out,
        smooth,
        window_size=(10, 11),
        overlap=2,
        pad_mode="reflect",
        cog=True,
    )
    res = read_raster(out)
    expected = smooth(arr)
    np.testing.assert_allclose(res.data, expected, rtol=1e-6, atol=1e-6)
    assert is_cog(out)


def test_tiny_1px_raster_with_halo_and_cog(tmp_path: Path) -> None:
    arr = np.array([[[42.0]]], dtype=np.float32)
    src = _write_tif(tmp_path / "tiny.tif", arr, nodata=-9999.0)
    out = tmp_path / "tiny_cog.tif"

    apply_windowed(
        src,
        out,
        lambda x: x * 2.0,
        window_size=16,
        overlap=2,
        pad_mode="reflect",
        cog=True,
    )
    assert is_cog(out)
    res = read_raster(out)
    assert res.shape == (1, 1, 1)
    assert float(res.data[0, 0, 0]) == pytest.approx(84.0)


def test_pad_mode_constant_uses_pad_value(tmp_path: Path) -> None:
    arr = np.ones((1, 10, 10), dtype=np.float32)
    src = _write_tif(tmp_path / "one.tif", arr)
    out = tmp_path / "const.tif"

    apply_windowed(
        src,
        out,
        lambda x: uniform_filter(x, size=(1, 3, 3), mode="nearest"),
        window_size=5,
        overlap=1,
        pad_mode="constant",
        pad_value=0.0,
        cog=False,
    )
    res = read_raster(out)
    # Corner pixel sees 5 zeros and 4 ones in 3x3 window -> 4/9.
    assert float(res.data[0, 0, 0]) == pytest.approx(4.0 / 9.0, abs=1e-6)
    # Interior pixel sees all ones -> 1.0.
    assert float(res.data[0, 5, 5]) == pytest.approx(1.0, abs=1e-6)


def test_sequence_and_mapping_inputs_with_2d_and_3d_outputs(tmp_path: Path) -> None:
    a = np.full((1, 16, 16), 3.0, dtype=np.float32)
    b = np.full((1, 16, 16), 5.0, dtype=np.float32)
    pa = _write_tif(tmp_path / "a.tif", a)
    pb = _write_tif(tmp_path / "b.tif", b)

    out_seq = tmp_path / "seq.tif"
    apply_windowed(
        [pa, pb],
        out_seq,
        lambda xs: np.concatenate([xs[0] + xs[1], xs[1] - xs[0]], axis=0),
        window_size=8,
        cog=False,
    )
    res_seq = read_raster(out_seq)
    assert res_seq.shape == (2, 16, 16)
    assert float(res_seq.data[0, 0, 0]) == pytest.approx(8.0)
    assert float(res_seq.data[1, 0, 0]) == pytest.approx(2.0)

    out_map = tmp_path / "map.tif"
    apply_windowed(
        {"red": pa, "nir": pb},
        out_map,
        lambda d: (d["nir"][0] - d["red"][0]) / (d["nir"][0] + d["red"][0]),
        window_size=8,
        cog=False,
    )
    res_map = read_raster(out_map)
    assert res_map.shape == (1, 16, 16)
    assert float(res_map.data[0, 0, 0]) == pytest.approx(0.25)


def test_nodata_skip_first_empty_and_modes(tmp_path: Path) -> None:
    arr = np.full((2, 16, 16), -9999.0, dtype=np.float32)
    # Only bottom-right window has valid data; first windows are empty.
    arr[:, 8:, 8:] = 10.0
    # Make one band valid and one band nodata on pixel (8, 8) to test any vs all.
    arr[0, 8, 8] = -9999.0
    arr[1, 8, 8] = 7.0
    src = _write_tif(tmp_path / "nd.tif", arr, nodata=-9999.0)

    calls = 0

    def fn(x: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return x[0] + x[1]

    progress_events: list[tuple[int, int]] = []
    out_any = tmp_path / "nd_any.tif"
    apply_windowed(
        src,
        out_any,
        fn,
        window_size=8,
        nodata_mode="any",
        nodata=-9999.0,
        skip_nodata_windows=True,
        cog=False,
        progress=lambda done, total: progress_events.append((done, total)),
    )
    assert calls == 1
    assert progress_events == [(1, 4), (2, 4), (3, 4), (4, 4)]
    res_any = read_raster(out_any)
    assert float(res_any.data[0, 0, 0]) == -9999.0
    assert float(res_any.data[0, 8, 8]) == -9999.0
    assert float(res_any.data[0, 10, 10]) == pytest.approx(20.0)

    # With nodata_mode="all", pixel (8, 8) is NOT masked because band 2 is valid.
    out_all = tmp_path / "nd_all.tif"
    apply_windowed(
        src,
        out_all,
        lambda x: x[1],
        window_size=8,
        nodata_mode="all",
        nodata=-9999.0,
        cog=False,
    )
    res_all = read_raster(out_all)
    assert float(res_all.data[0, 8, 8]) == pytest.approx(7.0)
    assert float(res_all.data[0, 0, 0]) == -9999.0


def test_nan_nodata_and_nodata_to_nan_int_promotion(tmp_path: Path) -> None:
    arr = np.array([[[1, 2], [0, 4]]], dtype=np.uint16)
    src = _write_tif(tmp_path / "int_nd.tif", arr, nodata=0)
    out = tmp_path / "float_nan.tif"

    seen_dtypes: list[np.dtype[Any]] = []

    def fn(x: np.ndarray) -> np.ndarray:
        seen_dtypes.append(x.dtype)
        return x * 2.0

    apply_windowed(
        src,
        out,
        fn,
        window_size=2,
        nodata_to_nan=True,
        nodata=float("nan"),
        cog=False,
    )
    assert seen_dtypes == [np.dtype("float32")]
    res = read_raster(out)
    assert np.isnan(res.data[0, 1, 0])
    assert float(res.data[0, 0, 1]) == pytest.approx(4.0)

    # Existing NaN nodata raster handled via np.isnan
    f_arr = np.array([[[np.nan, 3.0], [5.0, np.nan]]], dtype=np.float32)
    f_src = _write_tif(tmp_path / "f_nan.tif", f_arr, nodata=float("nan"))
    f_out = tmp_path / "f_nan_out.tif"
    apply_windowed(
        f_src,
        f_out,
        lambda x: x + 1.0,
        window_size=2,
        nodata=float("nan"),
        cog=False,
    )
    f_res = read_raster(f_out)
    assert np.isnan(f_res.data[0, 0, 0])
    assert float(f_res.data[0, 0, 1]) == pytest.approx(4.0)


def test_all_empty_raster_and_int_without_nodata_errors(tmp_path: Path) -> None:
    empty = np.full((1, 8, 8), -9999.0, dtype=np.float32)
    src_empty = _write_tif(tmp_path / "empty.tif", empty, nodata=-9999.0)
    with pytest.raises(ValueError, match="All windows were skipped"):
        apply_windowed(
            src_empty,
            tmp_path / "empty_out.tif",
            lambda x: x,
            window_size=4,
            cog=False,
        )

    partial_int = np.array([[[0, 2], [3, 4]]], dtype=np.int16)
    src_int = _write_tif(tmp_path / "pint.tif", partial_int, nodata=0)
    with pytest.raises(ValueError, match="explicit nodata value"):
        apply_windowed(
            src_int,
            tmp_path / "pint_out.tif",
            lambda x: x.astype(np.int16),
            window_size=2,
            nodata=None,
            cog=False,
        )


def test_align_false_raises_and_align_true_uses_warped_vrt(tmp_path: Path) -> None:
    ref_arr = np.full((1, 20, 20), 2.0, dtype=np.float32)
    coarse_arr = np.full((1, 10, 10), 6.0, dtype=np.float32)
    p_ref = _write_tif(tmp_path / "ref.tif", ref_arr, res=10.0)
    p_coarse = _write_tif(tmp_path / "coarse.tif", coarse_arr, res=20.0)

    with pytest.raises(ValueError, match="does not match the reference grid"):
        apply_windowed(
            [p_ref, p_coarse],
            tmp_path / "fail_align.tif",
            lambda xs: xs[0] + xs[1],
            align=False,
            cog=False,
        )

    out = tmp_path / "aligned.tif"
    apply_windowed(
        [p_ref, p_coarse],
        out,
        lambda xs: xs[0] + xs[1],
        window_size=10,
        align=True,
        resampling=[Resampling.nearest, Resampling.nearest],
        cog=False,
    )
    res = read_raster(out)
    assert res.shape == (1, 20, 20)
    np.testing.assert_allclose(res.data, 8.0)


def test_stale_scales_offsets_dropped_when_count_or_dtype_changes(
    tmp_path: Path,
) -> None:
    arr = np.full((2, 8, 8), 10, dtype=np.uint16)
    src = _write_tif(
        tmp_path / "scaled.tif",
        arr,
        scales=(0.001, 0.001),
        offsets=(-0.1, -0.1),
    )
    out = tmp_path / "out_f32.tif"
    apply_windowed(
        src,
        out,
        lambda x: x[0].astype(np.float32),
        window_size=4,
        cog=False,
    )
    with rasterio.open(out) as ds:
        assert ds.count == 1
        assert ds.dtypes == ("float32",)
        assert ds.scales == (1.0,)
        assert ds.offsets == (0.0,)


def test_validation_errors_and_temp_cleanup_on_exception(tmp_path: Path) -> None:
    arr = np.ones((1, 8, 8), dtype=np.float32)
    src = _write_tif(tmp_path / "src.tif", arr)

    # Collision with input
    with pytest.raises(ValueError, match="collides with input"):
        apply_windowed(src, src, lambda x: x, overwrite=True, cog=False)

    # Negative overlap
    with pytest.raises(ValueError, match="non-negative integer"):
        apply_windowed(src, tmp_path / "bad.tif", lambda x: x, overlap=-1, cog=False)

    # Existing output with overwrite=False
    existing = _write_tif(tmp_path / "existing.tif", arr)
    with pytest.raises(FileExistsError):
        apply_windowed(src, existing, lambda x: x, overwrite=False, cog=False)

    # Output spatial shape mismatch
    with pytest.raises(ValueError, match="does not match padded window shape"):
        apply_windowed(
            src,
            tmp_path / "bad_shape.tif",
            lambda x: x[:, :2, :2],
            window_size=4,
            cog=False,
        )

    # Exception inside func cleans up all temporary files in output parent
    out_dir = tmp_path / "clean"
    out_dir.mkdir()
    out_fail = out_dir / "fail.tif"

    def boom(x: np.ndarray) -> np.ndarray:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        apply_windowed(src, out_fail, boom, window_size=4, cog=True)

    assert not out_fail.exists()
    assert list(out_dir.iterdir()) == []


def test_export_visible_on_io_module() -> None:
    assert "apply_windowed" in eb.io.__all__
    assert eb.io.apply_windowed is apply_windowed

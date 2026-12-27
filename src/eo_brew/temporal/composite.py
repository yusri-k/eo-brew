"""Cloud-free multi-temporal compositing utilities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from eo_brew._internal import RasterInput, check_overwrite, save_raster_output
from eo_brew.io.align import align_rasters
from eo_brew.io.raster import RasterData
from eo_brew.io.stack import _assert_same_grids, _validate_raster_sequence

_COMPOSITE_METHODS = frozenset({"median", "mean", "min", "max", "std", "percentile"})


def temporal_composite(
    rasters: Sequence[RasterInput],
    *,
    method: Literal["median", "mean", "min", "max", "std", "percentile"] = "median",
    percentile: float = 50.0,
    align: bool = False,
    reference_index: int = 0,
    resampling: str = "bilinear",
    nodata: int | float | None = None,
    out_path: str | Path | None = None,
    cog: bool = False,
    overwrite: bool = True,
) -> RasterData:
    """Create a cloud-free temporal composite across multiple multi-band dates.

    Reduces a multi-date raster time series per band while ignoring NoData and
    non-finite (e.g., cloud-masked) observations. Processes one band at a time
    to keep peak memory low and operates strictly on pixels with at least one
    valid observation so all-cloudy pixels remain NoData without NumPy
    all-NaN warnings.

    Parameters
    ----------
    rasters : Sequence[str | Path | RasterData]
        Non-empty sequence of multi-date rasters sharing the same band count.
        Input ``RasterData`` objects are never mutated.
    method : {"median", "mean", "min", "max", "std", "percentile"}, optional
        Temporal aggregation statistic (case-insensitive), by default ``"median"``.
    percentile : float, optional
        Percentile in ``[0.0, 100.0]`` used when ``method="percentile"``,
        by default ``50.0``.
    align : bool, optional
        If ``True``, aligns all dates onto ``rasters[reference_index]`` via
        :func:`eo_brew.io.align_rasters`, by default ``False``.
    reference_index : int, optional
        0-based index of the reference date defining output grid, descriptions,
        and default NoData, by default ``0``.
    resampling : str, optional
        Resampling kernel forwarded to ``align_rasters`` when ``align=True``,
        by default ``"bilinear"``.
    nodata : int | float | None, optional
        Output NoData value. Defaults to ``rasters[reference_index].nodata`` if
        defined, otherwise ``np.nan``.
    out_path : str | Path | None, optional
        If provided, writes the composite raster to disk.
    cog : bool, optional
        If ``True`` and ``out_path`` is provided, writes a Cloud-Optimized
        GeoTIFF via :func:`eo_brew.io.write_cog`, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        Composite 3D ``float32`` raster with the same band count and grid as
        ``rasters[reference_index]``.
    """
    if not isinstance(method, str) or method.strip().lower() not in _COMPOSITE_METHODS:
        valid_str = ", ".join(sorted(_COMPOSITE_METHODS))
        msg = f"Unknown composite method {method!r}. Expected one of: {valid_str}."
        raise ValueError(msg)
    method_norm = method.strip().lower()

    if method_norm == "percentile":
        if (
            isinstance(percentile, bool)
            or not isinstance(percentile, (int, float))
            or not math.isfinite(float(percentile))
            or not (0.0 <= float(percentile) <= 100.0)
        ):
            msg = f"percentile must be a finite number in [0, 100], got {percentile!r}."
            raise ValueError(msg)

    check_overwrite(out_path, overwrite)
    loaded, _ = _validate_raster_sequence(rasters, reference_index)

    expected_count = loaded[reference_index].count
    for idx, r in enumerate(loaded):
        if r.count != expected_count:
            msg = (
                f"All rasters must have the same band count: raster at index {idx} "
                f"has {r.count} bands, expected {expected_count}."
            )
            raise ValueError(msg)

    if align:
        aligned = align_rasters(
            loaded,
            reference=loaded[reference_index],
            resampling=resampling,
        )
    else:
        _assert_same_grids(loaded, reference_index)
        aligned = loaded

    ref = aligned[reference_index]
    if nodata is not None:
        effective_nodata = float(nodata)
    elif ref.nodata is not None:
        effective_nodata = float(ref.nodata)
    else:
        effective_nodata = float("nan")
    nodata_f32 = np.float32(effective_nodata)

    n_dates = len(aligned)
    height, width = ref.height, ref.width
    out_data = np.full(
        (expected_count, height, width),
        nodata_f32,
        dtype=np.float32,
    )

    for b in range(expected_count):
        stack = np.full((n_dates, height, width), np.nan, dtype=np.float64)
        for t_idx, r in enumerate(aligned):
            band_slice = r.data[b]
            if isinstance(band_slice, np.ma.MaskedArray):
                raw = np.asarray(band_slice.data)
                invalid = np.array(
                    np.ma.getmaskarray(band_slice), dtype=bool, copy=True
                )
            else:
                raw = np.asarray(band_slice)
                invalid = np.zeros(raw.shape, dtype=bool)

            vals = raw.astype(np.float64, copy=True)
            invalid |= ~np.isfinite(vals)
            if r.nodata is not None and not (
                isinstance(r.nodata, (float, np.floating))
                and math.isnan(float(r.nodata))
            ):
                invalid |= raw == r.nodata

            vals[invalid] = np.nan
            stack[t_idx] = vals

        valid_any = np.any(np.isfinite(stack), axis=0)
        if not np.any(valid_any):
            continue

        valid_slice = stack[:, valid_any]
        if method_norm == "median":
            reduced = np.nanmedian(valid_slice, axis=0)
        elif method_norm == "mean":
            reduced = np.nanmean(valid_slice, axis=0)
        elif method_norm == "min":
            reduced = np.nanmin(valid_slice, axis=0)
        elif method_norm == "max":
            reduced = np.nanmax(valid_slice, axis=0)
        elif method_norm == "std":
            reduced = np.nanstd(valid_slice, axis=0)
        else:
            reduced = np.nanpercentile(valid_slice, float(percentile), axis=0)

        out_data[b, valid_any] = reduced.astype(np.float32)

    out_profile: dict[str, Any] = dict(ref.profile)
    if not out_profile.get("tiled", False):
        out_profile.pop("blockxsize", None)
        out_profile.pop("blockysize", None)
    out_profile.update(
        driver="GTiff",
        dtype="float32",
        count=expected_count,
        height=height,
        width=width,
        crs=ref.crs,
        transform=ref.transform,
        nodata=effective_nodata,
    )

    result = RasterData(
        data=out_data,
        profile=out_profile,
        crs=ref.crs,
        transform=ref.transform,
        nodata=effective_nodata,
        descriptions=ref.descriptions,
    )
    save_raster_output(result, out_path, cog=cog, overwrite=overwrite)
    return result

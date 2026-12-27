"""Sensor-agnostic per-band raster normalization utilities."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np

from eo_brew._internal import (
    RasterInput,
    check_overwrite,
    load_raster,
    save_raster_output,
)
from eo_brew.io.raster import RasterData

NormMethod = Literal["zscore", "minmax", "percentile"]

_VALID_NORM_METHODS = frozenset({"zscore", "minmax", "percentile"})
_EPS = 1e-12


def normalize_raster(
    raster: RasterInput,
    *,
    method: NormMethod = "zscore",
    percentiles: tuple[float, float] = (2.0, 98.0),
    clip: bool = True,
    nodata: int | float | None = None,
    out_path: str | Path | None = None,
    cog: bool = False,
    overwrite: bool = True,
) -> RasterData:
    """Normalize each band of a raster independently using z-score, min-max, or stretch.

    Parameters
    ----------
    raster : str | Path | RasterData
        Input raster stack. Never mutated.
    method : {"zscore", "minmax", "percentile"}, optional
        Per-band normalization strategy (case-insensitive), by default
        ``"zscore"``.
    percentiles : tuple[float, float], optional
        Lower and upper percentile bounds ``(low, high)`` with
        ``0.0 <= low < high <= 100.0`` when ``method="percentile"``, by default
        ``(2.0, 98.0)``.
    clip : bool, optional
        When ``method="percentile"``, clips valid outputs to ``[0.0, 1.0]`` if
        ``True``, by default ``True``.
    nodata : int | float | None, optional
        Output NoData value. Defaults to ``raster.nodata`` if defined, otherwise
        ``np.nan``.
    out_path : str | Path | None, optional
        If provided, writes the normalized raster to disk.
    cog : bool, optional
        If ``True`` and ``out_path`` is provided, writes a Cloud-Optimized
        GeoTIFF via :func:`eo_brew.io.write_cog`, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        Normalized 3D ``float32`` raster with updated profile and preserved
        ``descriptions``.
    """
    check_overwrite(out_path, overwrite)
    method_key = method.strip().lower()
    if method_key not in _VALID_NORM_METHODS:
        valid = ", ".join(sorted(_VALID_NORM_METHODS))
        msg = f"Unknown normalization method {method!r}. Valid options: {valid}."
        raise ValueError(msg)

    p_low_pct, p_high_pct = 2.0, 98.0
    if method_key == "percentile":
        if len(percentiles) != 2:
            msg = f"percentiles must be a 2-tuple (low, high), got {percentiles!r}."
            raise ValueError(msg)
        p_low_pct, p_high_pct = float(percentiles[0]), float(percentiles[1])
        if (
            not (math.isfinite(p_low_pct) and math.isfinite(p_high_pct))
            or p_low_pct < 0.0
            or p_high_pct > 100.0
            or p_low_pct >= p_high_pct
        ):
            msg = (
                "percentiles must satisfy 0.0 <= low < high <= 100.0, "
                f"got {percentiles!r}."
            )
            raise ValueError(msg)

    src_raster = load_raster(raster)

    if isinstance(src_raster.data, np.ma.MaskedArray):
        raw_3d = np.asarray(src_raster.data.data)
        mask_3d = np.array(np.ma.getmaskarray(src_raster.data), dtype=bool, copy=True)
    else:
        raw_3d = np.asarray(src_raster.data)
        mask_3d = np.zeros(raw_3d.shape, dtype=bool)

    src_nodata = src_raster.nodata
    has_concrete_nodata = src_nodata is not None and not (
        isinstance(src_nodata, (float, np.floating)) and math.isnan(float(src_nodata))
    )

    if nodata is not None:
        effective_nodata = float(nodata)
    elif src_nodata is not None:
        effective_nodata = float(src_nodata)
    else:
        effective_nodata = float("nan")
    nodata_f32 = np.float32(effective_nodata)

    out_data = np.full(src_raster.shape, nodata_f32, dtype=np.float32)

    for band_idx in range(src_raster.count):
        band_raw = raw_3d[band_idx]
        band_f64 = band_raw.astype(np.float64, copy=True)
        invalid = mask_3d[band_idx] | ~np.isfinite(band_f64)
        if has_concrete_nodata:
            invalid |= band_raw == src_nodata
        valid = ~invalid

        if not np.any(valid):
            continue

        valid_vals = band_f64[valid]
        if method_key == "zscore":
            mean = float(np.mean(valid_vals))
            std = float(np.std(valid_vals))
            norm = (
                np.zeros_like(valid_vals) if std < _EPS else (valid_vals - mean) / std
            )
        elif method_key == "minmax":
            vmin = float(np.min(valid_vals))
            vmax = float(np.max(valid_vals))
            span = vmax - vmin
            norm = (
                np.zeros_like(valid_vals) if span < _EPS else (valid_vals - vmin) / span
            )
        else:
            p_low, p_high = np.percentile(valid_vals, [p_low_pct, p_high_pct])
            span = float(p_high - p_low)
            if span < _EPS:
                norm = np.zeros_like(valid_vals)
            else:
                norm = (valid_vals - float(p_low)) / span
                if clip:
                    norm = np.clip(norm, 0.0, 1.0)

        out_data[band_idx, valid] = norm.astype(np.float32)

    out_profile: dict[str, Any] = dict(src_raster.profile)
    if not out_profile.get("tiled", False):
        out_profile.pop("blockxsize", None)
        out_profile.pop("blockysize", None)
    out_profile.update(
        driver="GTiff",
        dtype="float32",
        count=src_raster.count,
        height=src_raster.height,
        width=src_raster.width,
        crs=src_raster.crs,
        transform=src_raster.transform,
        nodata=effective_nodata,
    )

    result = RasterData(
        data=out_data,
        profile=out_profile,
        crs=src_raster.crs,
        transform=src_raster.transform,
        nodata=effective_nodata,
        descriptions=src_raster.descriptions,
    )

    save_raster_output(result, out_path, cog=cog, overwrite=overwrite)
    return result

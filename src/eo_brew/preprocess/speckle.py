"""Windowed SAR speckle filtering (Lee and Frost) using pure NumPy."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
import rasterio

from eo_brew.io.windowed import apply_windowed

SpeckleMethod: TypeAlias = Literal["lee", "frost"]
SarScale: TypeAlias = Literal["linear", "db"]

_VALID_METHODS = frozenset({"lee", "frost"})
_VALID_SCALES = frozenset({"linear", "db"})
_EPS = 1e-12


def _validate_positive_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"{name} must be a positive number, got {value!r}."
        raise ValueError(msg)
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        msg = f"{name} must be finite and > 0, got {value!r}."
        raise ValueError(msg)
    return out


def _filter_band_core(
    band: np.ndarray,
    *,
    method: SpeckleMethod,
    size: int,
    enl: float,
    damping: float,
) -> np.ndarray:
    """Filter a single 2D float64 padded band and return the core result."""
    r = size // 2
    h_pad, w_pad = band.shape
    h_core = h_pad - 2 * r
    w_core = w_pad - 2 * r
    center = band[r : r + h_core, r : r + w_core]
    center_valid = np.isfinite(center)

    sum_x = np.zeros((h_core, w_core), dtype=np.float64)
    sum_x2 = np.zeros((h_core, w_core), dtype=np.float64)
    count = np.zeros((h_core, w_core), dtype=np.float64)

    for dy in range(size):
        y0 = dy
        y1 = dy + h_core
        for dx in range(size):
            x0 = dx
            x1 = dx + w_core
            nb = band[y0:y1, x0:x1]
            valid = np.isfinite(nb)
            safe_nb = np.where(valid, nb, 0.0)
            sum_x += safe_nb
            sum_x2 += safe_nb * safe_nb
            count += valid

    has_valid = count > 0.0
    mean = np.divide(
        sum_x,
        count,
        out=np.full((h_core, w_core), np.nan, dtype=np.float64),
        where=has_valid,
    )
    mean_sq = np.divide(
        sum_x2,
        count,
        out=np.zeros((h_core, w_core), dtype=np.float64),
        where=has_valid,
    )
    var = np.maximum(mean_sq - mean * mean, 0.0)
    ci2 = var / np.maximum(mean * mean, _EPS)

    if method == "lee":
        cu2 = 1.0 / enl
        w = np.clip((ci2 - cu2) / np.maximum(ci2 * (1.0 + cu2), _EPS), 0.0, 1.0)
        res = mean + w * (center - mean)
    else:
        num = np.zeros((h_core, w_core), dtype=np.float64)
        den = np.zeros((h_core, w_core), dtype=np.float64)
        safe_ci2 = np.where(np.isfinite(ci2), ci2, 0.0)
        for dy in range(size):
            y0 = dy
            y1 = dy + h_core
            for dx in range(size):
                x0 = dx
                x1 = dx + w_core
                dist = math.hypot(dy - r, dx - r)
                nb = band[y0:y1, x0:x1]
                valid = np.isfinite(nb)
                wt = np.where(valid, np.exp(-damping * safe_ci2 * dist), 0.0)
                num += wt * np.where(valid, nb, 0.0)
                den += wt
        res = np.where(den > 0.0, num / np.maximum(den, _EPS), center)

    res[~center_valid] = np.nan
    return res


def speckle_filter(
    source: str | Path,
    output_path: str | Path,
    *,
    method: SpeckleMethod = "lee",
    size: int = 5,
    scale: SarScale = "linear",
    enl: float = 4.4,
    damping: float = 2.0,
    window_size: int | tuple[int, int] | None = None,
    dtype: str | np.dtype[Any] = "float32",
    nodata: float | int | None = np.nan,
    cog: bool = True,
    compress: str | None = "deflate",
    blocksize: int = 512,
    overwrite: bool = False,
    progress: Callable[[int, int], Any] | None = None,
) -> Path:
    """Apply NaN-safe Lee or Frost SAR speckle filtering window-by-window.

    Filtering is strictly performed in **linear power space**. When
    ``scale="db"``, input values are converted via ``10 ** (x / 10)`` before
    filtering and converted back via ``10 * log10(max(out, eps))`` afterward,
    preserving ``NaN`` positions.

    Window statistics ignore ``NaN`` neighbors so nodata borders and
    coastlines do not bleed into valid pixels. Windowing, halo padding
    (``overlap = size // 2``), overwrite guards, and atomic COG writing are
    delegated to :func:`eo_brew.io.apply_windowed`.

    Parameters
    ----------
    source : str | Path
        Input SAR raster path.
    output_path : str | Path
        Destination GeoTIFF or Cloud-Optimized GeoTIFF path.
    method : {"lee", "frost"}, optional
        Speckle filter algorithm, by default ``"lee"``.
    size : int, optional
        Odd kernel window size ``>= 3``, by default ``5``.
    scale : {"linear", "db"}, optional
        Intensity scale of the input raster, by default ``"linear"``.
    enl : float, optional
        Equivalent Number of Looks used by the Lee filter (``> 0``), by
        default ``4.4`` (typical Sentinel-1 GRD IW).
    damping : float, optional
        Exponential damping factor used by the Frost filter (``> 0``), by
        default ``2.0``.
    window_size : int | tuple[int, int] | None, optional
        Core processing window size passed to
        :func:`eo_brew.io.apply_windowed`.
    dtype : str | np.dtype, optional
        Output raster data type, by default ``"float32"``.
    nodata : float | int | None, optional
        Output NoData sentinel, by default ``np.nan``.
    cog : bool, optional
        If ``True``, write a Cloud-Optimized GeoTIFF atomically, by default
        ``True``.
    compress : str | None, optional
        Compression codec, by default ``"deflate"``.
    blocksize : int, optional
        Internal tile size in pixels, by default ``512``.
    overwrite : bool, optional
        Whether to overwrite an existing ``output_path``, by default ``False``.
    progress : Callable[[int, int], Any] | None, optional
        Optional progress callback ``(completed_windows, total_windows)``.

    Returns
    -------
    Path
        Path to the written filtered raster.
    """
    if method not in _VALID_METHODS:
        msg = (
            f"Unsupported speckle filter method {method!r}. "
            f"Expected one of {sorted(_VALID_METHODS)!r}."
        )
        raise ValueError(msg)
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)):
        msg = f"size must be an odd integer >= 3, got {size!r}."
        raise ValueError(msg)
    size_int = int(size)
    if size_int < 3 or size_int % 2 == 0:
        msg = f"size must be an odd integer >= 3, got {size_int}."
        raise ValueError(msg)
    if scale not in _VALID_SCALES:
        msg = f"Unsupported scale {scale!r}. Expected one of {sorted(_VALID_SCALES)!r}."
        raise ValueError(msg)
    enl_val = _validate_positive_float(enl, "enl")
    damping_val = _validate_positive_float(damping, "damping")

    with rasterio.open(source) as src:
        descriptions = tuple(src.descriptions)
        band_count = int(src.count)

    out_dtype = np.dtype(dtype)
    r = size_int // 2

    def _apply_block(block: np.ndarray) -> np.ndarray:
        arr = np.asarray(block, dtype=np.float64)
        n_b, h_pad, w_pad = arr.shape
        out = np.full((n_b, h_pad, w_pad), np.nan, dtype=np.float64)

        if scale == "db":
            lin_arr = np.where(np.isfinite(arr), np.power(10.0, arr / 10.0), np.nan)
        else:
            lin_arr = arr

        for b in range(n_b):
            core = _filter_band_core(
                lin_arr[b],
                method=method,
                size=size_int,
                enl=enl_val,
                damping=damping_val,
            )
            if scale == "db":
                valid = np.isfinite(core)
                core_db = np.full_like(core, np.nan)
                core_db[valid] = 10.0 * np.log10(np.maximum(core[valid], _EPS))
                out[b, r : h_pad - r, r : w_pad - r] = core_db
            else:
                out[b, r : h_pad - r, r : w_pad - r] = core

        return out.astype(out_dtype, copy=False)

    return apply_windowed(
        source,
        output_path,
        _apply_block,
        window_size=window_size,
        overlap=r,
        pad_mode="reflect",
        nodata_mode="ignore",
        nodata_to_nan=True,
        skip_nodata_windows=False,
        dtype=out_dtype,
        count=band_count,
        nodata=nodata,
        band_descriptions=descriptions if any(descriptions) else None,
        cog=cog,
        compress=compress,
        blocksize=blocksize,
        overwrite=overwrite,
        progress=progress,
    )

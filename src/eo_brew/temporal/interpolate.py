"""Windowed temporal gap-filling interpolation for multi-date raster stacks."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
import rasterio
from rasterio.enums import Resampling

from eo_brew.io.windowed import ResamplingInput, apply_windowed

InterpMethod: TypeAlias = Literal["linear", "pchip", "nearest"]
DateLike: TypeAlias = date | datetime | str | int | float

_VALID_METHODS = frozenset({"linear", "pchip", "nearest"})


def _parse_dates(
    dates: Sequence[DateLike],
) -> tuple[np.ndarray, list[str]]:
    """Convert dates to strictly increasing numeric days and human-readable labels."""
    if isinstance(dates, (str, bytes)) or not isinstance(dates, Sequence):
        msg = f"dates must be a sequence, got {type(dates).__name__}."
        raise TypeError(msg)
    if len(dates) < 2:
        msg = f"dates must contain at least 2 entries, got {len(dates)}."
        raise ValueError(msg)

    raw_vals: list[float] = []
    labels: list[str] = []
    seen_mode: str | None = None

    for idx, item in enumerate(dates):
        if isinstance(item, bool):
            msg = (
                f"dates[{idx}] must be a date, datetime, ISO string, "
                "or number, not bool."
            )
            raise ValueError(msg)
        if isinstance(item, datetime):
            if seen_mode == "num":
                msg = "Cannot mix date/datetime/ISO strings with numeric dates."
                raise ValueError(msg)
            seen_mode = "date"
            frac = (
                item.hour * 3600.0
                + item.minute * 60.0
                + item.second
                + item.microsecond / 1e6
            ) / 86400.0
            raw_vals.append(float(item.toordinal()) + frac)
            labels.append(item.date().isoformat())
        elif isinstance(item, date):
            if seen_mode == "num":
                msg = "Cannot mix date/datetime/ISO strings with numeric dates."
                raise ValueError(msg)
            seen_mode = "date"
            raw_vals.append(float(item.toordinal()))
            labels.append(item.isoformat())
        elif isinstance(item, str):
            if seen_mode == "num":
                msg = "Cannot mix date/datetime/ISO strings with numeric dates."
                raise ValueError(msg)
            seen_mode = "date"
            text = item.strip()
            try:
                if "T" in text or " " in text:
                    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
                    frac = (
                        dt.hour * 3600.0
                        + dt.minute * 60.0
                        + dt.second
                        + dt.microsecond / 1e6
                    ) / 86400.0
                    raw_vals.append(float(dt.toordinal()) + frac)
                    labels.append(dt.date().isoformat())
                else:
                    d = date.fromisoformat(text)
                    raw_vals.append(float(d.toordinal()))
                    labels.append(d.isoformat())
            except ValueError as exc:
                msg = f"Invalid ISO-8601 date string at index {idx}: {item!r}."
                raise ValueError(msg) from exc
        elif isinstance(item, (int, float, np.integer, np.floating)):
            if seen_mode == "date":
                msg = "Cannot mix date/datetime/ISO strings with numeric dates."
                raise ValueError(msg)
            seen_mode = "num"
            val = float(item)
            if not math.isfinite(val):
                msg = f"Numeric date at index {idx} must be finite, got {item!r}."
                raise ValueError(msg)
            raw_vals.append(val)
            labels.append(str(item))
        else:
            msg = (
                f"dates[{idx}] must be date, datetime, ISO string, or number, "
                f"got {type(item).__name__}."
            )
            raise TypeError(msg)

    t_arr = np.asarray(raw_vals, dtype=np.float64)
    t_arr = t_arr - t_arr[0]
    if not np.all(np.diff(t_arr) > 0.0):
        msg = "dates must be strictly increasing."
        raise ValueError(msg)
    return t_arr, labels


def _fill_pattern_group(
    y_group: np.ndarray,
    t_all: np.ndarray,
    valid_mask: np.ndarray,
    *,
    method: InterpMethod,
    max_gap: float | None,
    extrapolate: bool,
    pchip_cls: Any | None,
) -> np.ndarray:
    """Interpolate a group of series ``(T, N)`` sharing the same ``valid_mask``."""
    out = y_group.copy()
    valid_idx = np.flatnonzero(valid_mask)
    n_valid = int(valid_idx.size)
    if n_valid <= 1:
        return out

    miss_idx = np.flatnonzero(~valid_mask)
    if miss_idx.size == 0:
        return out

    t_v = t_all[valid_idx]
    y_v = y_group[valid_idx]  # (n_valid, N)
    t_first = t_v[0]
    t_last = t_v[-1]

    # Classify missing indices into left, interior, right
    t_miss = t_all[miss_idx]
    left_sel = t_miss < t_first
    right_sel = t_miss > t_last
    inner_sel = ~(left_sel | right_sel)

    inner_idx = miss_idx[inner_sel]
    left_idx = miss_idx[left_sel]
    right_idx = miss_idx[right_sel]

    # Filter by max_gap
    if inner_idx.size > 0:
        t_in = t_all[inner_idx]
        pos = np.searchsorted(t_v, t_in)
        gaps = t_v[pos] - t_v[pos - 1]
        if max_gap is not None:
            keep = gaps <= max_gap
            inner_idx = inner_idx[keep]
            t_in = t_in[keep]
            pos = pos[keep]
        if inner_idx.size > 0:
            if method == "linear" or (method == "pchip" and n_valid == 2):
                t0 = t_v[pos - 1]
                t1 = t_v[pos]
                alpha = ((t_in - t0) / (t1 - t0))[:, np.newaxis]
                out[inner_idx] = (1.0 - alpha) * y_v[pos - 1] + alpha * y_v[pos]
            elif method == "nearest":
                dl = t_in - t_v[pos - 1]
                dr = t_v[pos] - t_in
                pick = np.where(dl <= dr, pos - 1, pos)
                out[inner_idx] = y_v[pick]
            else:
                assert pchip_cls is not None
                interp = pchip_cls(t_v, y_v, axis=0, extrapolate=False)
                out[inner_idx] = interp(t_in)

    if extrapolate:
        if left_idx.size > 0:
            t_l = t_all[left_idx]
            if max_gap is not None:
                keep_l = (t_first - t_l) <= max_gap
                left_idx = left_idx[keep_l]
                t_l = t_l[keep_l]
            if left_idx.size > 0:
                if method == "pchip" and n_valid >= 3:
                    assert pchip_cls is not None
                    interp = pchip_cls(t_v, y_v, axis=0, extrapolate=True)
                    out[left_idx] = interp(t_l)
                elif method == "linear" or (method == "pchip" and n_valid == 2):
                    slope = (y_v[1] - y_v[0]) / (t_v[1] - t_v[0])
                    out[left_idx] = y_v[0] + (t_l - t_v[0])[:, np.newaxis] * slope
                else:
                    out[left_idx] = y_v[0]

        if right_idx.size > 0:
            t_r = t_all[right_idx]
            if max_gap is not None:
                keep_r = (t_r - t_last) <= max_gap
                right_idx = right_idx[keep_r]
                t_r = t_r[keep_r]
            if right_idx.size > 0:
                if method == "pchip" and n_valid >= 3:
                    assert pchip_cls is not None
                    interp = pchip_cls(t_v, y_v, axis=0, extrapolate=True)
                    out[right_idx] = interp(t_r)
                elif method == "linear" or (method == "pchip" and n_valid == 2):
                    slope = (y_v[-1] - y_v[-2]) / (t_v[-1] - t_v[-2])
                    out[right_idx] = y_v[-1] + (t_r - t_v[-1])[:, np.newaxis] * slope
                else:
                    out[right_idx] = y_v[-1]

    return out


def interpolate_time_series(
    sources: Sequence[str | Path],
    dates: Sequence[DateLike],
    output_path: str | Path,
    *,
    method: InterpMethod = "linear",
    max_gap: float | None = None,
    extrapolate: bool = False,
    align: bool = False,
    resampling: ResamplingInput = Resampling.bilinear,
    window_size: int | tuple[int, int] | None = None,
    dtype: str | np.dtype[Any] = "float32",
    nodata: float | int | None = np.nan,
    cog: bool = True,
    compress: str | None = "deflate",
    blocksize: int = 512,
    overwrite: bool = False,
    progress: Callable[[int, int], Any] | None = None,
) -> Path:
    """Gap-fill a multi-date raster time series and write a stacked ``T * B`` COG.

    Uses :func:`eo_brew.io.apply_windowed` with ``overlap=0``,
    ``nodata_mode="ignore"`` (so clouds on one date never mask other dates),
    and ``nodata_to_nan=True``. Originally finite observations are preserved
    unchanged.

    Output bands are ordered by date then band
    (``(t0_b1, ..., t0_bB, t1_b1, ..., t_{T-1}_bB)``) with descriptions
    ``"{date_label}_b{band}"``.

    ``"linear"`` and ``"nearest"`` use pure NumPy. ``"pchip"`` lazy-imports
    :class:`scipy.interpolate.PchipInterpolator` and automatically falls back
    to linear interpolation for series with only 2 valid observations.

    Parameters
    ----------
    sources : Sequence[str | Path]
        Input raster paths in chronological order corresponding to ``dates``.
    dates : Sequence[date | datetime | str | int | float]
        Strictly increasing acquisition dates (ISO-8601 strings,
        ``date``/``datetime`` objects, or numeric day offsets).
    output_path : str | Path
        Destination stacked GeoTIFF or Cloud-Optimized GeoTIFF path.
    method : {"linear", "pchip", "nearest"}, optional
        Temporal interpolation method, by default ``"linear"``.
    max_gap : float | None, optional
        Maximum allowed gap in days (``t_next - t_prev <= max_gap`` for interior
        gaps, or nearest distance ``<= max_gap`` when ``extrapolate=True``).
        Pass ``None`` to allow arbitrarily long gaps, by default ``None``.
    extrapolate : bool, optional
        If ``False``, leading/trailing missing dates stay ``NaN``. If ``True``,
        edge gaps are filled (subject to ``max_gap``), by default ``False``.
    align : bool, optional
        If ``True``, lazily align mismatched inputs to the first raster via
        :class:`rasterio.vrt.WarpedVRT`, by default ``False``.
    resampling : str | Resampling | Sequence | Mapping, optional
        Resampling kernel(s) used when ``align=True``, by default
        ``Resampling.bilinear``.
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
        Path to the written stacked interpolated raster.
    """
    if method not in _VALID_METHODS:
        msg = (
            f"Unsupported interpolation method {method!r}. "
            f"Expected one of {sorted(_VALID_METHODS)!r}."
        )
        raise ValueError(msg)
    if max_gap is not None and (
        isinstance(max_gap, bool)
        or not isinstance(max_gap, (int, float))
        or not math.isfinite(float(max_gap))
        or float(max_gap) <= 0.0
    ):
        msg = f"max_gap must be a finite number > 0 or None, got {max_gap!r}."
        raise ValueError(msg)

    src_list = list(sources)
    if len(src_list) < 2:
        msg = f"sources must contain at least 2 rasters, got {len(src_list)}."
        raise ValueError(msg)

    t_all, date_labels = _parse_dates(dates)
    if len(src_list) != len(date_labels):
        msg = (
            f"Number of sources ({len(src_list)}) must match number of dates "
            f"({len(date_labels)})."
        )
        raise ValueError(msg)

    pchip_cls: Any | None = None
    if method == "pchip":
        try:
            from scipy.interpolate import PchipInterpolator

            pchip_cls = PchipInterpolator
        except ImportError as exc:
            msg = (
                "scipy is required for method='pchip'. "
                "Install it with: pip install scipy"
            )
            raise ImportError(msg) from exc

    band_counts: list[int] = []
    for src_path in src_list:
        with rasterio.open(src_path) as src:
            band_counts.append(int(src.count))
    n_bands = band_counts[0]
    if any(c != n_bands for c in band_counts):
        msg = (
            "All input rasters must have the same band count for "
            f"interpolate_time_series, got {band_counts}."
        )
        raise ValueError(msg)

    n_dates = len(src_list)
    n_out = n_dates * n_bands
    descriptions = tuple(
        f"{label}_b{b}" for label in date_labels for b in range(1, n_bands + 1)
    )
    out_dtype = np.dtype(dtype)
    gap_limit = float(max_gap) if max_gap is not None else None

    def _interp_window(blocks: Sequence[np.ndarray]) -> np.ndarray:
        # Shape: (T, B, H, W) -> (T, B * H * W)
        stack = np.stack(
            [np.asarray(blk, dtype=np.float64) for blk in blocks],
            axis=0,
        )
        t_len, b_len, h, w = stack.shape
        series = stack.reshape(t_len, b_len * h * w)
        finite = np.isfinite(series)  # (T, N)

        # Fast path: no missing values anywhere in window
        if np.all(finite):
            return stack.reshape(t_len * b_len, h, w).astype(out_dtype, copy=False)

        result = series.copy()
        # Group series by identical validity mask along time axis
        packed = np.packbits(finite.T, axis=1)  # (N, ceil(T/8))
        unique_masks, inv = np.unique(packed, axis=0, return_inverse=True)

        for grp_idx in range(unique_masks.shape[0]):
            cols = np.flatnonzero(inv == grp_idx)
            vmask = finite[:, cols[0]]
            if np.all(vmask) or int(np.count_nonzero(vmask)) <= 1:
                continue
            result[:, cols] = _fill_pattern_group(
                series[:, cols],
                t_all,
                vmask,
                method=method,
                max_gap=gap_limit,
                extrapolate=extrapolate,
                pchip_cls=pchip_cls,
            )

        return result.reshape(t_len * b_len, h, w).astype(out_dtype, copy=False)

    return apply_windowed(
        src_list,
        output_path,
        _interp_window,
        window_size=window_size,
        overlap=0,
        nodata_mode="ignore",
        nodata_to_nan=True,
        skip_nodata_windows=False,
        align=align,
        resampling=resampling,
        dtype=out_dtype,
        count=n_out,
        nodata=nodata,
        band_descriptions=descriptions,
        cog=cog,
        compress=compress,
        blocksize=blocksize,
        overwrite=overwrite,
        progress=progress,
    )

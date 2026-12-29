"""Two-pass Dark Object Subtraction (DOS1) haze correction in pure NumPy."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling

from eo_brew.io.windowed import apply_windowed


def _validate_target_bands(
    bands: Sequence[int] | None,
    src_count: int,
) -> list[int]:
    """Validate optional 1-based band indices and return 1-based list."""
    if bands is None:
        return list(range(1, src_count + 1))
    if isinstance(bands, (str, bytes)) or not isinstance(bands, Sequence):
        msg = f"bands must be a sequence of 1-based ints, got {type(bands).__name__}."
        raise TypeError(msg)
    if len(bands) == 0:
        msg = "bands sequence must not be empty."
        raise ValueError(msg)
    out: list[int] = []
    for idx in bands:
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
            msg = f"Band indices must be integers, got {idx!r}."
            raise TypeError(msg)
        band_int = int(idx)
        if band_int < 1 or band_int > src_count:
            msg = (
                f"Band index {band_int} out of bounds for raster "
                f"with {src_count} bands."
            )
            raise ValueError(msg)
        out.append(band_int)
    return out


def _valid_float_values(
    arr: np.ndarray,
    src_nodata: int | float | None,
) -> np.ndarray:
    """Extract 1D finite non-nodata values as ``float64``."""
    data = np.asarray(arr, dtype=np.float64)
    valid = np.isfinite(data)
    if src_nodata is not None and not (
        isinstance(src_nodata, (float, np.floating)) and math.isnan(float(src_nodata))
    ):
        valid &= data != float(src_nodata)
    return data[valid]


def dos_correct(
    source: str | Path,
    output_path: str | Path,
    *,
    percentile: float = 1.0,
    dark_values: Sequence[float] | np.ndarray | None = None,
    path_radiance_offset: float = 0.0,
    clip_min: float | None = 0.0,
    bands: Sequence[int] | None = None,
    max_sample_pixels: int = 1_000_000,
    window_size: int | tuple[int, int] | None = None,
    dtype: str | np.dtype[Any] = "float32",
    nodata: float | int | None = np.nan,
    cog: bool = True,
    compress: str | None = "deflate",
    blocksize: int = 512,
    overwrite: bool = False,
    progress: Callable[[int, int], Any] | None = None,
) -> Path:
    """Apply two-pass global Dark Object Subtraction (DOS1) haze correction.

    DOS1 is **additive haze subtraction only**: for each selected band, every
    valid pixel is transformed as ``out = x - (dark_value - path_radiance_offset)``.
    Ensure radiometric scaling (e.g., :func:`eo_brew.preprocess.scale_reflectance`)
    is applied consistently before or after ``dos_correct``.

    - **Pass 1** (when ``dark_values is None``): estimates one global dark
      value per band across the entire scene using exact percentiles when
      ``height * width <= max_sample_pixels``, or a RAM-safe evenly strided
      read otherwise. No per-tile dark values are ever used.
    - **Pass 2**: subtracts the global haze value window-by-window via
      :func:`eo_brew.io.apply_windowed` (``overlap=0``,
      ``nodata_mode="ignore"``, ``nodata_to_nan=True``).

    Parameters
    ----------
    source : str | Path
        Input multi-band optical raster path.
    output_path : str | Path
        Destination GeoTIFF or Cloud-Optimized GeoTIFF path.
    percentile : float, optional
        Lower percentile in ``[0.0, 100.0)`` used to estimate global dark
        object values when ``dark_values is None``, by default ``1.0``.
    dark_values : Sequence[float] | np.ndarray | None, optional
        Optional explicit per-band dark values (length matching selected
        ``bands``). Skips Pass 1 when provided.
    path_radiance_offset : float, optional
        Optional expected surface reflectance/radiance floor of the dark
        object subtracted from ``dark_value`` (``haze = dark - offset``), by
        default ``0.0``.
    clip_min : float | None, optional
        Minimum value to clip valid outputs to (e.g., ``0.0``). Pass ``None``
        to disable lower clipping, by default ``0.0``.
    bands : Sequence[int] | None, optional
        Optional 1-based band indices to process and write. If ``None``, all
        bands are corrected.
    max_sample_pixels : int, optional
        Maximum pixels per band used for exact Pass 1 percentile estimation
        before switching to strided decimated sampling, by default
        ``1_000_000``.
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
        Path to the written haze-corrected raster.
    """
    if (
        isinstance(percentile, bool)
        or not isinstance(percentile, (int, float))
        or not math.isfinite(float(percentile))
        or not (0.0 <= float(percentile) < 100.0)
    ):
        msg = f"percentile must be finite in [0.0, 100.0), got {percentile!r}."
        raise ValueError(msg)
    if (
        isinstance(max_sample_pixels, bool)
        or not isinstance(max_sample_pixels, (int, np.integer))
        or int(max_sample_pixels) <= 0
    ):
        msg = f"max_sample_pixels must be an integer > 0, got {max_sample_pixels!r}."
        raise ValueError(msg)
    if (
        isinstance(path_radiance_offset, bool)
        or not isinstance(path_radiance_offset, (int, float))
        or not math.isfinite(float(path_radiance_offset))
    ):
        msg = (
            "path_radiance_offset must be a finite number, "
            f"got {path_radiance_offset!r}."
        )
        raise ValueError(msg)
    if clip_min is not None and (
        isinstance(clip_min, bool)
        or not isinstance(clip_min, (int, float))
        or not math.isfinite(float(clip_min))
    ):
        msg = f"clip_min must be a finite number or None, got {clip_min!r}."
        raise ValueError(msg)

    with rasterio.open(source) as src:
        src_count = int(src.count)
        height = int(src.height)
        width = int(src.width)
        src_nodata = src.nodata
        all_descs = tuple(src.descriptions)

        target_bands = _validate_target_bands(bands, src_count)
        n_target = len(target_bands)
        selected_descs = tuple(all_descs[b - 1] for b in target_bands)

        if dark_values is not None:
            dv_arr = np.asarray(dark_values, dtype=np.float64)
            if dv_arr.ndim != 1 or dv_arr.size != n_target:
                msg = (
                    f"dark_values must be a 1D sequence of length {n_target}, "
                    f"got shape {dv_arr.shape}."
                )
                raise ValueError(msg)
            if not np.all(np.isfinite(dv_arr)):
                msg = "dark_values must contain only finite values."
                raise ValueError(msg)
            resolved_dark = dv_arr
        else:
            total_px = height * width
            max_px = int(max_sample_pixels)
            if total_px <= max_px:
                out_shape = (height, width)
            else:
                stride = math.ceil(math.sqrt(float(total_px) / float(max_px)))
                out_h = max(1, math.ceil(height / stride))
                out_w = max(1, math.ceil(width / stride))
                out_shape = (out_h, out_w)

            computed: list[float] = []
            for b_idx in target_bands:
                if total_px <= max_px:
                    sample = src.read(b_idx)
                else:
                    sample = src.read(
                        b_idx,
                        out_shape=out_shape,
                        resampling=Resampling.nearest,
                    )
                valid_vals = _valid_float_values(sample, src_nodata)
                if valid_vals.size == 0:
                    msg = f"Band {b_idx} has zero valid finite pixels for DOS1."
                    raise ValueError(msg)
                computed.append(float(np.percentile(valid_vals, float(percentile))))
            resolved_dark = np.asarray(computed, dtype=np.float64)

    band_idx_0based = np.asarray([b - 1 for b in target_bands], dtype=np.intp)
    haze = (resolved_dark - float(path_radiance_offset))[:, np.newaxis, np.newaxis]
    out_dtype = np.dtype(dtype)
    clip_val = float(clip_min) if clip_min is not None else None

    def _subtract_haze(block: np.ndarray) -> np.ndarray:
        arr = np.asarray(block[band_idx_0based], dtype=np.float64)
        valid = np.isfinite(arr)
        out = arr - haze
        if clip_val is not None:
            out = np.where(valid, np.maximum(out, clip_val), np.nan)
        else:
            out = np.where(valid, out, np.nan)
        return out.astype(out_dtype, copy=False)

    return apply_windowed(
        source,
        output_path,
        _subtract_haze,
        window_size=window_size,
        overlap=0,
        nodata_mode="ignore",
        nodata_to_nan=True,
        skip_nodata_windows=False,
        dtype=out_dtype,
        count=n_target,
        nodata=nodata,
        band_descriptions=selected_descs if any(selected_descs) else None,
        cog=cog,
        compress=compress,
        blocksize=blocksize,
        overwrite=overwrite,
        progress=progress,
    )

"""Windowed linear spectral unmixing (NNLS and FCLS) with lazy SciPy import."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from eo_brew.io.windowed import apply_windowed
from eo_brew.spectral.similarity import _validate_bands


def _validate_endmembers(endmembers: np.ndarray | Sequence[Any]) -> np.ndarray:
    """Validate and return endmember matrix as contiguous 2D ``float64`` ``(K, B)``."""
    arr = np.asarray(endmembers, dtype=np.float64)
    if arr.ndim != 2:
        msg = (
            "endmembers must be a 2D array of shape (K, B), "
            f"got {arr.ndim}D with shape {arr.shape}."
        )
        raise ValueError(msg)
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        msg = f"endmembers must have K >= 1 and B >= 1, got shape {arr.shape}."
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = "endmembers must contain only finite values (no NaN or inf)."
        raise ValueError(msg)
    return np.ascontiguousarray(arr, dtype=np.float64)


def spectral_unmix(
    raster_path: str | Path,
    endmembers: np.ndarray | Sequence[Any],
    output_path: str | Path,
    *,
    bands: Sequence[int] | None = None,
    endmember_names: Sequence[str] | None = None,
    sum_to_one: bool = False,
    sum_to_one_weight: float = 10.0,
    include_rmse: bool = False,
    window_size: int | tuple[int, int] | None = None,
    dtype: str | np.dtype[Any] = "float32",
    nodata: float | int | None = np.nan,
    cog: bool = True,
    compress: str | None = "deflate",
    blocksize: int = 512,
    overwrite: bool = False,
    progress: Callable[[int, int], Any] | None = None,
) -> Path:
    """Estimate per-pixel endmember abundances via non-negative least squares.

    Solves the linear mixing model ``min ||E.T @ f - y||_2`` subject to
    ``f >= 0`` in ``float64`` for each finite pixel using
    :func:`scipy.optimize.nnls` (lazy-imported).

    When ``sum_to_one=True``, approximates the Fully Constrained Least Squares
    (FCLS) sum-to-one constraint by appending a weighted row
    ``delta = sum_to_one_weight * max(||E||_F, 1.0)`` to ``E.T`` and ``delta``
    to ``y``. Larger ``sum_to_one_weight`` enforces ``sum(f) ≈ 1.0`` more
    tightly at the expense of exact spectral reconstruction residual.

    Parameters
    ----------
    raster_path : str | Path
        Path to the multi-band input raster.
    endmembers : array_like
        2D finite array of shape ``(K, B)`` containing ``K`` reference
        endmember spectra across ``B`` bands.
    output_path : str | Path
        Destination GeoTIFF or Cloud-Optimized GeoTIFF path.
    bands : Sequence[int] | None, optional
        Optional 1-based band indices (matching ``rasterio`` convention) to
        select a subset of bands. Must match ``B``.
    endmember_names : Sequence[str] | None, optional
        Optional names for the ``K`` output abundance bands. Defaults to
        ``("endmember_1", ..., "endmember_K")``.
    sum_to_one : bool, optional
        If ``True``, apply approximate sum-to-one FCLS augmentation, by default
        ``False``.
    sum_to_one_weight : float, optional
        Positive weight multiplier for the FCLS sum-to-one row, by default
        ``10.0``.
    include_rmse : bool, optional
        If ``True``, append an ``"rmse"`` band reporting spectral
        reconstruction RMSE computed on the **unaugmented** ``E.T`` and ``y``,
        by default ``False``.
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
        Path to the written abundance (and optional RMSE) raster.
    """
    try:
        from scipy.optimize import nnls
    except ImportError as exc:
        msg = (
            "scipy is required for spectral_unmix(). Install it with: pip install scipy"
        )
        raise ImportError(msg) from exc

    if (
        isinstance(sum_to_one_weight, bool)
        or not isinstance(sum_to_one_weight, (int, float))
        or not math.isfinite(float(sum_to_one_weight))
        or float(sum_to_one_weight) <= 0.0
    ):
        msg = (
            f"sum_to_one_weight must be a finite number > 0, got {sum_to_one_weight!r}."
        )
        raise ValueError(msg)

    emb = _validate_endmembers(endmembers)
    n_endmembers, n_emb_bands = emb.shape

    with rasterio.open(raster_path) as src:
        src_count = int(src.count)

    band_idx_0based = _validate_bands(bands, src_count)
    selected_count = (
        int(band_idx_0based.size) if band_idx_0based is not None else src_count
    )
    if n_emb_bands != selected_count:
        msg = (
            f"endmembers band count ({n_emb_bands}) does not match the selected "
            f"band count ({selected_count})."
        )
        raise ValueError(msg)

    if n_endmembers > n_emb_bands:
        warnings.warn(
            f"spectral_unmix is underdetermined: {n_endmembers} endmembers "
            f"for {n_emb_bands} bands.",
            UserWarning,
            stacklevel=2,
        )

    if endmember_names is not None:
        if len(endmember_names) != n_endmembers:
            msg = (
                f"endmember_names length ({len(endmember_names)}) must match "
                f"number of endmembers ({n_endmembers})."
            )
            raise ValueError(msg)
        base_names = [str(name) for name in endmember_names]
    else:
        base_names = [f"endmember_{i}" for i in range(1, n_endmembers + 1)]

    descriptions = tuple(base_names + (["rmse"] if include_rmse else []))
    n_out = n_endmembers + (1 if include_rmse else 0)
    out_dtype = np.dtype(dtype)

    design = np.ascontiguousarray(emb.T, dtype=np.float64)
    delta = float(sum_to_one_weight) * max(float(np.linalg.norm(emb)), 1.0)
    if sum_to_one:
        design_solve = np.vstack(
            [design, np.full((1, n_endmembers), delta, dtype=np.float64)]
        )
    else:
        design_solve = design

    def _unmix_window(block: np.ndarray) -> np.ndarray:
        x = (
            np.asarray(block[band_idx_0based], dtype=np.float64)
            if band_idx_0based is not None
            else np.asarray(block, dtype=np.float64)
        )
        n_b, h, w = x.shape
        x_flat = x.reshape(n_b, h * w)
        valid_indices = np.flatnonzero(np.all(np.isfinite(x_flat), axis=0))

        out = np.full((n_out, h * w), np.nan, dtype=np.float64)
        if valid_indices.size > 0:
            y_buf = np.empty(n_b + 1, dtype=np.float64) if sum_to_one else None
            if y_buf is not None:
                y_buf[-1] = delta
            for col_idx in valid_indices:
                y = x_flat[:, col_idx]
                if y_buf is not None:
                    y_buf[:-1] = y
                    f, _ = nnls(design_solve, y_buf)
                else:
                    f, _ = nnls(design_solve, y)
                out[:n_endmembers, col_idx] = f
                if include_rmse:
                    resid = y - design @ f
                    out[n_endmembers, col_idx] = math.sqrt(
                        float(np.mean(resid * resid))
                    )

        return out.reshape(n_out, h, w).astype(out_dtype, copy=False)

    return apply_windowed(
        raster_path,
        output_path,
        _unmix_window,
        window_size=window_size,
        overlap=0,
        nodata_mode="any",
        nodata_to_nan=True,
        skip_nodata_windows=True,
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

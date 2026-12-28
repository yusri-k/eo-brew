"""Windowed vector similarity and distance over multi-band rasters."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
import rasterio

from eo_brew.io.windowed import apply_windowed

SimilarityMetric: TypeAlias = Literal["cosine", "cosine_distance", "euclidean"]

_VALID_METRICS = frozenset({"cosine", "cosine_distance", "euclidean"})


def _validate_reference(reference: np.ndarray | Sequence[Any]) -> np.ndarray:
    """Validate and normalize reference vector(s) to 2D ``float64`` ``(K, B)``."""
    ref = np.asarray(reference, dtype=np.float64)
    if ref.ndim == 1:
        ref = ref[np.newaxis, :]
    elif ref.ndim != 2:
        msg = (
            "reference must be a 1D (B,) or 2D (K, B) array, "
            f"got {ref.ndim}D with shape {ref.shape}."
        )
        raise ValueError(msg)

    if ref.size == 0 or ref.shape[0] == 0 or ref.shape[1] == 0:
        msg = f"reference must be non-empty, got shape {ref.shape}."
        raise ValueError(msg)

    if not np.all(np.isfinite(ref)):
        msg = "reference must contain only finite values (no NaN or inf)."
        raise ValueError(msg)

    return np.ascontiguousarray(ref, dtype=np.float64)


def _validate_bands(
    bands: Sequence[int] | None,
    src_count: int,
) -> np.ndarray | None:
    """Validate 1-based band indices and return 0-based index array or ``None``."""
    if bands is None:
        return None
    if isinstance(bands, (str, bytes)) or not isinstance(bands, Sequence):
        msg = f"bands must be a sequence of 1-based ints, got {type(bands).__name__}."
        raise TypeError(msg)
    if len(bands) == 0:
        msg = "bands sequence must not be empty."
        raise ValueError(msg)

    indices: list[int] = []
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
        indices.append(band_int - 1)
    return np.asarray(indices, dtype=np.intp)


def raster_similarity(
    raster_path: str | Path,
    reference: np.ndarray | Sequence[Any],
    output_path: str | Path,
    *,
    metric: SimilarityMetric = "cosine",
    bands: Sequence[int] | None = None,
    window_size: int | tuple[int, int] | None = None,
    dtype: str | np.dtype[Any] = "float32",
    nodata: float | int | None = np.nan,
    band_descriptions: Sequence[str | None] | None = None,
    cog: bool = True,
    compress: str | None = "deflate",
    blocksize: int = 512,
    overwrite: bool = False,
    progress: Callable[[int, int], Any] | None = None,
) -> Path:
    """Compute per-pixel similarity or distance to reference vector(s).

    Streams ``raster_path`` window-by-window via
    :func:`eo_brew.io.apply_windowed` and compares each pixel vector against
    one or more target vectors—ideal for high-dimensional GeoFM embeddings
    (e.g., 64–128 bands) or hyperspectral stacks.

    All dot products and norms are evaluated in ``float64`` for numerical
    stability before casting the output array to ``dtype``.

    Metric direction conventions:

    - ``"cosine"``: range ``[-1, 1]`` (**higher = more similar**).
    - ``"cosine_distance"``: ``1 - cosine``, range ``[0, 2]``
      (**lower = more similar**).
    - ``"euclidean"``: L2 distance, range ``[0, +inf)``
      (**lower = more similar**).

    Parameters
    ----------
    raster_path : str | Path
        Path to the multi-band input raster.
    reference : array_like
        1D vector of shape ``(B,)`` producing a 1-band output, or 2D array of
        shape ``(K, B)`` producing a ``K``-band output (one band per target
        vector). Must be finite and non-empty.
    output_path : str | Path
        Destination GeoTIFF or Cloud-Optimized GeoTIFF path.
    metric : {"cosine", "cosine_distance", "euclidean"}, optional
        Similarity or distance metric, by default ``"cosine"``.
    bands : Sequence[int] | None, optional
        Optional 1-based band indices (matching ``rasterio`` convention) to
        compare a subset of bands. If ``None``, all bands are used.
    window_size : int | tuple[int, int] | None, optional
        Core processing window size passed to
        :func:`eo_brew.io.apply_windowed`.
    dtype : str | np.dtype, optional
        Output raster data type, by default ``"float32"``.
    nodata : float | int | None, optional
        Output NoData sentinel, by default ``np.nan``.
    band_descriptions : Sequence[str | None] | None, optional
        Optional output band descriptions. Defaults to
        ``("similarity_1", ..., "similarity_K")``.
    cog : bool, optional
        If ``True``, write a Cloud-Optimized GeoTIFF atomically, by default
        ``True``.
    compress : str | None, optional
        Compression codec (e.g., ``"deflate"``, ``"lzw"``), by default
        ``"deflate"``.
    blocksize : int, optional
        Internal tile size in pixels, by default ``512``.
    overwrite : bool, optional
        Whether to overwrite an existing ``output_path``, by default ``False``.
    progress : Callable[[int, int], Any] | None, optional
        Optional progress callback ``(completed_windows, total_windows)``.

    Returns
    -------
    Path
        Path to the written similarity/distance raster.
    """
    if metric not in _VALID_METRICS:
        msg = (
            f"Unsupported metric {metric!r}. "
            f"Expected one of {sorted(_VALID_METRICS)!r}."
        )
        raise ValueError(msg)

    ref = _validate_reference(reference)
    n_targets, ref_dim = ref.shape

    with rasterio.open(raster_path) as src:
        src_count = int(src.count)

    band_idx_0based = _validate_bands(bands, src_count)
    selected_count = (
        int(band_idx_0based.size) if band_idx_0based is not None else src_count
    )
    if ref_dim != selected_count:
        msg = (
            f"reference vector length ({ref_dim}) does not match the selected "
            f"band count ({selected_count})."
        )
        raise ValueError(msg)

    out_dtype = np.dtype(dtype)
    descriptions: Sequence[str | None] = (
        band_descriptions
        if band_descriptions is not None
        else tuple(f"similarity_{i}" for i in range(1, n_targets + 1))
    )

    ref_norms = np.linalg.norm(ref, axis=1)

    def _compute_window(block: np.ndarray) -> np.ndarray:
        x = (
            np.asarray(block[band_idx_0based], dtype=np.float64)
            if band_idx_0based is not None
            else np.asarray(block, dtype=np.float64)
        )
        n_b, h, w = x.shape
        x_flat = x.reshape(n_b, h * w)
        valid = np.all(np.isfinite(x_flat), axis=0)

        out = np.full((n_targets, h * w), np.nan, dtype=np.float64)
        if np.any(valid):
            xv = x_flat[:, valid]
            if metric in ("cosine", "cosine_distance"):
                pix_norms = np.linalg.norm(xv, axis=0)
                dots = ref @ xv
                denom = ref_norms[:, np.newaxis] * pix_norms[np.newaxis, :]
                cos_vals = np.full((n_targets, xv.shape[1]), np.nan, dtype=np.float64)
                np.divide(dots, denom, out=cos_vals, where=denom > 0.0)
                cos_vals = np.clip(cos_vals, -1.0, 1.0)
                if metric == "cosine":
                    out[:, valid] = cos_vals
                else:
                    out[:, valid] = 1.0 - cos_vals
            else:
                for k in range(n_targets):
                    out[k, valid] = np.linalg.norm(
                        xv - ref[k, :, np.newaxis],
                        axis=0,
                    )

        return out.reshape(n_targets, h, w).astype(out_dtype, copy=False)

    return apply_windowed(
        raster_path,
        output_path,
        _compute_window,
        window_size=window_size,
        overlap=0,
        nodata_mode="any",
        nodata_to_nan=True,
        skip_nodata_windows=True,
        dtype=out_dtype,
        count=n_targets,
        nodata=nodata,
        band_descriptions=descriptions,
        cog=cog,
        compress=compress,
        blocksize=blocksize,
        overwrite=overwrite,
        progress=progress,
    )

"""Radiometric histogram matching utilities for cross-scene harmonization."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eo_brew._internal import (
    RasterInput,
    check_overwrite,
    extract_band_valid_mask,
    load_raster,
    resolve_band_indices,
    save_raster_output,
)
from eo_brew.io.raster import RasterData


def hist_match(
    source: RasterInput,
    reference: RasterInput,
    *,
    bands: Sequence[int | str] | None = None,
    nodata: int | float | None = None,
    out_path: str | Path | None = None,
    cog: bool = False,
    overwrite: bool = True,
) -> RasterData:
    """Match the per-band empirical CDF of ``source`` to ``reference``.

    Radiometrically harmonizes multi-date scenes or adjacent tiles using exact
    NumPy empirical CDF interpolation. ``source`` and ``reference`` do not need
    to share the same spatial dimensions, CRS, or transform.

    Parameters
    ----------
    source : str | Path | RasterData
        Source raster to radiometrically adjust. Never mutated.
    reference : str | Path | RasterData
        Reference raster defining target per-band distributions. Never mutated.
    bands : Sequence[int | str] | None, optional
        Optional subset of 1-based band indices or case-insensitive band names
        to match from both ``source`` and ``reference``. If ``None``, all bands
        are matched (requires ``source.count == reference.count``).
    nodata : int | float | None, optional
        Output NoData value. Defaults to ``source.nodata`` if defined, otherwise
        ``np.nan``.
    out_path : str | Path | None, optional
        If provided, writes the matched raster to disk.
    cog : bool, optional
        If ``True`` and ``out_path`` is provided, writes a Cloud-Optimized
        GeoTIFF via :func:`eo_brew.io.write_cog`, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        Radiometrically matched 3D ``float32`` raster on ``source``'s grid.
    """
    check_overwrite(out_path, overwrite)
    src_raster = load_raster(source)
    ref_raster = load_raster(reference)

    if bands is not None:
        src_indices = resolve_band_indices(src_raster, bands)
        ref_indices = resolve_band_indices(ref_raster, bands)
    else:
        if src_raster.count != ref_raster.count:
            msg = (
                f"source ({src_raster.count} bands) and reference "
                f"({ref_raster.count} bands) must have the same band count "
                "when bands is None."
            )
            raise ValueError(msg)
        src_indices = list(range(src_raster.count))
        ref_indices = list(range(ref_raster.count))

    if nodata is not None:
        effective_nodata = float(nodata)
    elif src_raster.nodata is not None:
        effective_nodata = float(src_raster.nodata)
    else:
        effective_nodata = float("nan")
    nodata_f32 = np.float32(effective_nodata)

    n_out = len(src_indices)
    out_data = np.full(
        (n_out, src_raster.height, src_raster.width),
        nodata_f32,
        dtype=np.float32,
    )

    for out_i, (si, ri) in enumerate(zip(src_indices, ref_indices, strict=True)):
        src_f64, src_valid = extract_band_valid_mask(src_raster, si)
        ref_f64, ref_valid = extract_band_valid_mask(ref_raster, ri)

        if not np.any(ref_valid):
            msg = (
                f"Reference band {ri + 1} contains no valid pixels for "
                "histogram matching."
            )
            raise ValueError(msg)

        if not np.any(src_valid):
            continue

        valid_src = src_f64[src_valid]
        valid_ref = ref_f64[ref_valid]

        ref_vals, ref_counts = np.unique(valid_ref, return_counts=True)
        if ref_vals.size == 1:
            matched_valid = np.full(valid_src.shape, ref_vals[0], dtype=np.float64)
        else:
            _, src_inv, src_counts = np.unique(
                valid_src,
                return_inverse=True,
                return_counts=True,
            )
            src_cdf = np.cumsum(src_counts, dtype=np.float64) / float(valid_src.size)
            ref_cdf = np.cumsum(ref_counts, dtype=np.float64) / float(valid_ref.size)
            mapped_unique = np.interp(src_cdf, ref_cdf, ref_vals)
            matched_valid = mapped_unique[src_inv.ravel()]

        out_data[out_i, src_valid] = matched_valid.astype(np.float32)

    out_descriptions = tuple(
        src_raster.descriptions[si] if si < len(src_raster.descriptions) else None
        for si in src_indices
    )
    out_profile: dict[str, Any] = dict(src_raster.profile)
    if not out_profile.get("tiled", False):
        out_profile.pop("blockxsize", None)
        out_profile.pop("blockysize", None)
    out_profile.update(
        driver="GTiff",
        dtype="float32",
        count=n_out,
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
        descriptions=out_descriptions,
    )

    save_raster_output(result, out_path, cog=cog, overwrite=overwrite)
    return result

"""Multi-raster layer stacking utilities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from rasterio.enums import Resampling

from eo_brew._internal import RasterInput, check_overwrite, save_raster_output
from eo_brew.io.align import align_rasters
from eo_brew.io.raster import RasterData, read_raster


def _validate_raster_sequence(
    rasters: Sequence[RasterInput],
    reference_index: int,
) -> tuple[list[RasterData], list[str | None]]:
    """Validate sequence of rasters, load paths without mutation, and keep stems."""
    if isinstance(rasters, (str, Path, bytes)):
        msg = "rasters must be a sequence of paths or RasterData, not a single path."
        raise TypeError(msg)

    items = list(rasters)
    if not items:
        msg = "rasters must contain at least one raster."
        raise ValueError(msg)

    if (
        isinstance(reference_index, bool)
        or not isinstance(reference_index, int)
        or not (0 <= reference_index < len(items))
    ):
        msg = (
            f"reference_index must be in [0, {len(items) - 1}], "
            f"got {reference_index!r}."
        )
        raise ValueError(msg)

    loaded: list[RasterData] = []
    stems: list[str | None] = []
    for item in items:
        if isinstance(item, RasterData):
            loaded.append(item)
            stems.append(None)
        elif isinstance(item, (str, Path)):
            path = Path(item)
            loaded.append(read_raster(path))
            stems.append(path.stem)
        else:
            msg = f"Expected str, Path, or RasterData, got {type(item).__name__}."
            raise TypeError(msg)

    return loaded, stems


def _assert_same_grids(rasters: Sequence[RasterData], reference_index: int) -> None:
    """Ensure all rasters share identical CRS, transform, height, and width."""
    ref = rasters[reference_index]
    for idx, r in enumerate(rasters):
        if idx == reference_index:
            continue
        same_grid = (
            r.crs == ref.crs
            and r.transform == ref.transform
            and r.height == ref.height
            and r.width == ref.width
        )
        if not same_grid:
            msg = (
                f"Raster at index {idx} does not match the reference grid at "
                f"index {reference_index} (crs, transform, height, and width must "
                "be identical). Pass align=True or align inputs first with "
                "eo_brew.io.align_rasters."
            )
            raise ValueError(msg)


def _extract_invalid_mask(raster: RasterData) -> tuple[np.ndarray, np.ndarray]:
    """Return raw 3D array and 3D boolean invalid-pixel mask without mutating input."""
    if isinstance(raster.data, np.ma.MaskedArray):
        raw = np.asarray(raster.data.data)
        invalid = np.array(np.ma.getmaskarray(raster.data), dtype=bool, copy=True)
    else:
        raw = np.asarray(raster.data)
        invalid = np.zeros(raw.shape, dtype=bool)

    if np.issubdtype(raw.dtype, np.floating):
        invalid |= ~np.isfinite(raw)

    nodata = raster.nodata
    if nodata is not None:
        if isinstance(nodata, (float, np.floating)) and math.isnan(float(nodata)):
            if np.issubdtype(raw.dtype, np.floating):
                invalid |= np.isnan(raw)
        else:
            invalid |= raw == nodata

    return raw, invalid


def stack_rasters(
    rasters: Sequence[RasterInput],
    *,
    align: bool = False,
    reference_index: int = 0,
    resampling: str | Resampling | Sequence[str | Resampling] = "bilinear",
    band_names: Sequence[str] | None = None,
    nodata: int | float | None = None,
    out_path: str | Path | None = None,
    cog: bool = False,
    overwrite: bool = True,
) -> RasterData:
    """Stack multiple single- or multi-band rasters into a single multi-band raster.

    Combines separate layers (for example optical bands, terrain derivatives,
    and spectral indices) along the band axis with optional automatic grid
    alignment, safe dtype promotion, NoData harmonization, and COG export.

    Parameters
    ----------
    rasters : Sequence[str | Path | RasterData]
        Non-empty sequence of rasters to concatenate along the band axis.
        Input ``RasterData`` objects are never mutated.
    align : bool, optional
        If ``True``, aligns all inputs onto ``rasters[reference_index]`` using
        :func:`eo_brew.io.align_rasters`. If ``False``, raises ``ValueError``
        when grids differ, by default ``False``.
    reference_index : int, optional
        0-based index of the reference raster whose grid and default NoData are
        used, by default ``0``.
    resampling : str | Resampling | Sequence[str | Resampling], optional
        Resampling kernel(s) forwarded to ``align_rasters`` when ``align=True``,
        by default ``"bilinear"``.
    band_names : Sequence[str] | None, optional
        Optional explicit band descriptions for the stacked output. Must match
        the total number of bands across all inputs.
    nodata : int | float | None, optional
        Output NoData value. Defaults to ``rasters[reference_index].nodata``.
        If a float/NaN (or out-of-range integer) NoData is applied to an
        integer dtype, the output dtype is safely promoted to ``float32``.
    out_path : str | Path | None, optional
        If provided, writes the stacked raster to disk.
    cog : bool, optional
        If ``True`` and ``out_path`` is provided, writes a Cloud-Optimized
        GeoTIFF via :func:`eo_brew.io.write_cog`, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        Combined 3D raster of shape ``(total_bands, height, width)``.
    """
    check_overwrite(out_path, overwrite)
    loaded, stems = _validate_raster_sequence(rasters, reference_index)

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
    out_dtype = np.result_type(*[r.data.dtype for r in aligned])
    effective_nodata: int | float | None = nodata if nodata is not None else ref.nodata

    if effective_nodata is not None and np.issubdtype(out_dtype, np.integer):
        info = np.iinfo(out_dtype)
        if isinstance(effective_nodata, (float, np.floating)):
            val = float(effective_nodata)
            if (
                nodata is not None
                or math.isnan(val)
                or not val.is_integer()
                or not (int(info.min) <= int(val) <= int(info.max))
            ):
                out_dtype = np.dtype(np.float32)
        elif not (int(info.min) <= int(effective_nodata) <= int(info.max)):
            out_dtype = np.dtype(np.float32)

    if effective_nodata is not None and np.issubdtype(out_dtype, np.floating):
        effective_nodata = float(effective_nodata)

    arrays: list[np.ndarray] = []
    for r in aligned:
        raw, invalid = _extract_invalid_mask(r)
        converted = raw.astype(out_dtype, copy=True)
        if effective_nodata is not None:
            converted[invalid] = effective_nodata
        arrays.append(converted)

    stacked = np.concatenate(arrays, axis=0)
    total_bands = int(stacked.shape[0])

    out_descriptions: tuple[str, ...]
    if band_names is not None:
        if isinstance(band_names, (str, bytes)):
            msg = "band_names must be a sequence of strings, not a single str."
            raise TypeError(msg)
        name_list = list(band_names)
        if len(name_list) != total_bands:
            msg = (
                f"band_names length ({len(name_list)}) must match total stacked "
                f"band count ({total_bands})."
            )
            raise ValueError(msg)
        out_descriptions = tuple(str(n) for n in name_list)
    else:
        desc_list: list[str] = []
        global_idx = 1
        for r, stem in zip(aligned, stems, strict=True):
            for local_idx in range(r.count):
                desc = (
                    r.descriptions[local_idx]
                    if local_idx < len(r.descriptions)
                    else None
                )
                if isinstance(desc, str) and desc.strip():
                    desc_list.append(desc)
                elif stem:
                    desc_list.append(f"{stem}_b{local_idx + 1}")
                else:
                    desc_list.append(f"band_{global_idx}")
                global_idx += 1
        out_descriptions = tuple(desc_list)

    out_profile: dict[str, Any] = dict(ref.profile)
    if not out_profile.get("tiled", False):
        out_profile.pop("blockxsize", None)
        out_profile.pop("blockysize", None)
    out_profile.update(
        driver="GTiff",
        dtype=str(out_dtype),
        count=total_bands,
        height=ref.height,
        width=ref.width,
        crs=ref.crs,
        transform=ref.transform,
        nodata=effective_nodata,
    )

    result = RasterData(
        data=stacked,
        profile=out_profile,
        crs=ref.crs,
        transform=ref.transform,
        nodata=effective_nodata,
        descriptions=out_descriptions,
    )
    save_raster_output(result, out_path, cog=cog, overwrite=overwrite)
    return result

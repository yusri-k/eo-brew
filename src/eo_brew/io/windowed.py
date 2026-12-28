"""Memory-safe windowed raster processing with halo padding and atomic COG output."""

from __future__ import annotations

import contextlib
import math
import os
import tempfile
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
import rasterio
import rasterio.shutil
from rasterio.enums import Resampling
from rasterio.io import DatasetReader, DatasetWriter
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from eo_brew.io.align import _resolve_resampling

NodataMode: TypeAlias = Literal["any", "all", "ignore"]
SourceInput: TypeAlias = str | Path | Sequence[str | Path] | Mapping[str, str | Path]
ResamplingInput: TypeAlias = (
    str | Resampling | Sequence[str | Resampling] | Mapping[str, str | Resampling]
)
NodataOverride: TypeAlias = (
    int | float | Sequence[int | float | None] | Mapping[str, int | float | None] | None
)

_VALID_NODATA_MODES = frozenset({"any", "all", "ignore"})


def _is_nan_value(value: int | float | None) -> bool:
    """Return ``True`` if ``value`` is a floating-point NaN."""
    return isinstance(value, (float, np.floating)) and math.isnan(float(value))


def _is_remote_uri(path: str | Path) -> bool:
    """Return ``True`` for GDAL virtual or URL-style URIs."""
    s = str(path)
    return s.startswith("/vsi") or "://" in s


def _normalize_sources(
    sources: SourceInput,
) -> tuple[Literal["single", "sequence", "mapping"], list[str], list[Path]]:
    """Normalize ``sources`` into mode, keys, and validated ``Path`` list."""
    if isinstance(sources, (str, Path)):
        return "single", ["__single__"], [Path(sources)]
    if isinstance(sources, bytes):
        msg = "sources must be a str, Path, Sequence, or Mapping, not bytes."
        raise TypeError(msg)
    if isinstance(sources, Mapping):
        if not sources:
            msg = "sources mapping must not be empty."
            raise ValueError(msg)
        keys: list[str] = []
        paths: list[Path] = []
        for key, value in sources.items():
            if not isinstance(value, (str, Path)):
                msg = (
                    f"Source path for key {key!r} must be str or Path, "
                    f"got {type(value).__name__}."
                )
                raise TypeError(msg)
            keys.append(str(key))
            paths.append(Path(value))
        return "mapping", keys, paths
    if isinstance(sources, Sequence):
        if not sources:
            msg = "sources sequence must not be empty."
            raise ValueError(msg)
        paths = []
        keys = []
        for idx, value in enumerate(sources):
            if not isinstance(value, (str, Path)):
                msg = (
                    f"Source path at index {idx} must be str or Path, "
                    f"got {type(value).__name__}."
                )
                raise TypeError(msg)
            keys.append(str(idx))
            paths.append(Path(value))
        return "sequence", keys, paths
    msg = (
        "sources must be a str, Path, Sequence[str | Path], or "
        f"Mapping[str, str | Path], got {type(sources).__name__}."
    )
    raise TypeError(msg)


def _resolve_per_input_nodata(
    src_nodata: NodataOverride,
    mode: Literal["single", "sequence", "mapping"],
    keys: list[str],
    datasets: Sequence[DatasetReader],
) -> list[int | float | None]:
    """Resolve effective NoData value for each input dataset."""
    if src_nodata is None:
        return [ds.nodata for ds in datasets]
    if isinstance(src_nodata, Mapping):
        if mode != "mapping":
            msg = "Mapping src_nodata is only supported when sources is a Mapping."
            raise ValueError(msg)
        if set(src_nodata.keys()) != set(keys):
            msg = (
                "src_nodata mapping keys must match sources keys. "
                f"Expected {sorted(keys)!r}, got {sorted(src_nodata.keys())!r}."
            )
            raise ValueError(msg)
        resolved: list[int | float | None] = []
        for key, ds in zip(keys, datasets, strict=True):
            override = src_nodata[key]
            resolved.append(ds.nodata if override is None else override)
        return resolved
    if isinstance(src_nodata, Sequence) and not isinstance(src_nodata, (str, bytes)):
        values = list(src_nodata)
        if len(values) != len(datasets):
            msg = (
                f"src_nodata sequence length ({len(values)}) must match "
                f"number of sources ({len(datasets)})."
            )
            raise ValueError(msg)
        return [
            ds.nodata if val is None else val
            for val, ds in zip(values, datasets, strict=True)
        ]
    if isinstance(src_nodata, bool) or not isinstance(
        src_nodata, (int, float, np.integer, np.floating)
    ):
        msg = (
            "src_nodata must be a number, None, Sequence, or Mapping, "
            f"got {type(src_nodata).__name__}."
        )
        raise TypeError(msg)
    scalar = (
        float(src_nodata)
        if isinstance(src_nodata, np.floating)
        else int(src_nodata)
        if isinstance(src_nodata, np.integer)
        else src_nodata
    )
    return [scalar for _ in datasets]


def _resolve_per_input_resampling(
    resampling: ResamplingInput,
    mode: Literal["single", "sequence", "mapping"],
    keys: list[str],
) -> list[Resampling]:
    """Resolve resampling method for each input dataset."""
    if isinstance(resampling, (str, Resampling)):
        method = _resolve_resampling(resampling)
        return [method for _ in keys]
    if isinstance(resampling, Mapping):
        if mode != "mapping":
            msg = "Mapping resampling is only supported when sources is a Mapping."
            raise ValueError(msg)
        if set(resampling.keys()) != set(keys):
            msg = (
                "resampling mapping keys must match sources keys. "
                f"Expected {sorted(keys)!r}, got {sorted(resampling.keys())!r}."
            )
            raise ValueError(msg)
        return [_resolve_resampling(resampling[k]) for k in keys]
    if isinstance(resampling, Sequence):
        items = list(resampling)
        if len(items) != len(keys):
            msg = (
                f"resampling sequence length ({len(items)}) must match "
                f"number of sources ({len(keys)})."
            )
            raise ValueError(msg)
        return [_resolve_resampling(item) for item in items]
    msg = (
        "resampling must be a str, Resampling, Sequence, or Mapping, "
        f"got {type(resampling).__name__}."
    )
    raise TypeError(msg)


def _resolve_window_size(
    window_size: int | tuple[int, int] | None,
    ref: DatasetReader,
) -> tuple[int, int]:
    """Return core window size as ``(height, width)``."""
    if window_size is None:
        if ref.is_tiled and ref.block_shapes:
            bh, bw = ref.block_shapes[0]
            if bh > 0 and bw > 0:
                return (int(bh), int(bw))
        return (512, 512)
    if isinstance(window_size, bool):
        msg = "window_size must be a positive int or 2-tuple of positive ints."
        raise ValueError(msg)
    if isinstance(window_size, int):
        if window_size <= 0:
            msg = f"window_size must be > 0, got {window_size}."
            raise ValueError(msg)
        return (window_size, window_size)
    if isinstance(window_size, tuple) and len(window_size) == 2:
        wh, ww = window_size
        if (
            isinstance(wh, bool)
            or isinstance(ww, bool)
            or not isinstance(wh, int)
            or not isinstance(ww, int)
            or wh <= 0
            or ww <= 0
        ):
            msg = (
                "window_size tuple must contain two positive integers, "
                f"got {window_size!r}."
            )
            raise ValueError(msg)
        return (wh, ww)
    msg = (
        "window_size must be None, a positive int, or a 2-tuple (height, width), "
        f"got {window_size!r}."
    )
    raise ValueError(msg)


def _compute_invalid_mask(
    arr: np.ndarray,
    nodata: int | float | None,
) -> np.ndarray:
    """Return 3D boolean invalid mask matching ``arr`` shape."""
    is_float = np.issubdtype(arr.dtype, np.floating)
    if nodata is None:
        return np.isnan(arr) if is_float else np.zeros(arr.shape, dtype=bool)
    if _is_nan_value(nodata):
        return np.isnan(arr) if is_float else np.zeros(arr.shape, dtype=bool)
    mask = arr == nodata
    if is_float:
        mask = mask | np.isnan(arr)
    return np.asarray(mask, dtype=bool)


def _reduce_core_invalid(
    arr_core: np.ndarray,
    nodata: int | float | None,
    nodata_mode: NodataMode,
) -> np.ndarray:
    """Reduce a 3D core array to a 2D boolean invalid-pixel mask."""
    if nodata_mode == "ignore":
        return np.zeros(arr_core.shape[1:], dtype=bool)
    inv_3d = _compute_invalid_mask(arr_core, nodata)
    if nodata_mode == "any":
        return np.asarray(np.any(inv_3d, axis=0), dtype=bool)
    return np.asarray(np.all(inv_3d, axis=0), dtype=bool)


def _combine_invalid_masks(
    masks: Sequence[np.ndarray],
    nodata_mode: NodataMode,
) -> np.ndarray:
    """Combine per-input 2D invalid masks according to ``nodata_mode``."""
    if nodata_mode == "ignore":
        return np.zeros(masks[0].shape, dtype=bool)
    combined = masks[0].copy()
    for mask in masks[1:]:
        if nodata_mode == "any":
            combined |= mask
        else:
            combined &= mask
    return combined


def _pad_array(
    arr: np.ndarray,
    pad_top: int,
    pad_bottom: int,
    pad_left: int,
    pad_right: int,
    *,
    pad_mode: str,
    pad_value: int | float | None,
    eff_nodata: int | float | None,
) -> np.ndarray:
    """Pad a 3D array along spatial axes only without using ``boundless=True``."""
    if pad_top == 0 and pad_bottom == 0 and pad_left == 0 and pad_right == 0:
        return arr

    pad_width = ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right))
    if pad_mode == "constant":
        if pad_value is not None:
            const_val: int | float = pad_value
        elif np.issubdtype(arr.dtype, np.floating):
            const_val = float("nan")
        elif eff_nodata is not None:
            const_val = eff_nodata
        else:
            const_val = 0
        return np.pad(arr, pad_width, mode="constant", constant_values=const_val)

    # Guard NumPy reflect mode on 1-pixel spatial axes where reflection is undefined.
    if pad_mode == "reflect" and (arr.shape[1] == 1 or arr.shape[2] == 1):
        return np.pad(arr, pad_width, mode="edge")

    return np.pad(arr, pad_width, mode=pad_mode)  # type: ignore[call-overload]


def _default_overview_resampling(out_dtype: np.dtype[Any]) -> str:
    """Select default COG overview resampling from output dtype."""
    if np.issubdtype(out_dtype, np.floating):
        return "average"
    return "nearest"


def _make_temp_tiff(parent: Path) -> Path:
    """Create and immediately close a temporary ``.tif`` path inside ``parent``."""
    fd, raw_path = tempfile.mkstemp(dir=parent, prefix=".eo_brew_win_", suffix=".tif")
    os.close(fd)
    return Path(raw_path)


def _open_temp_writer(
    tmp_tif: Path,
    ref: DatasetReader,
    *,
    out_count: int,
    out_dtype: np.dtype[Any],
    out_nodata: int | float | None,
    blocksize: int,
    compress: str | None,
    cog: bool,
    band_descriptions: Sequence[str | None] | None,
) -> DatasetWriter:
    """Open the tiled intermediate GeoTIFF writer with clean metadata."""
    profile: dict[str, Any] = dict(ref.profile)
    for stale_key in ("scales", "offsets", "colorinterp", "compress", "BIGTIFF"):
        profile.pop(stale_key, None)

    tile_size = max(16, int(math.ceil(blocksize / 16.0) * 16))
    profile.update(
        driver="GTiff",
        count=out_count,
        height=ref.height,
        width=ref.width,
        dtype=str(out_dtype),
        crs=ref.crs,
        transform=ref.transform,
        tiled=True,
        blockxsize=tile_size,
        blockysize=tile_size,
        BIGTIFF="IF_SAFER",
        nodata=out_nodata,
    )
    if not cog and compress is not None:
        profile["compress"] = compress.upper()

    dst = rasterio.open(tmp_tif, "w", **profile)
    if band_descriptions is not None:
        for idx, desc in enumerate(band_descriptions, start=1):
            if desc is not None:
                dst.set_band_description(idx, desc)

    # Preserve scales/offsets/colorinterp only when count and dtype are unchanged.
    same_layout = out_count == ref.count and out_dtype == np.dtype(ref.dtypes[0])
    if same_layout:
        with contextlib.suppress(Exception):
            if ref.scales and any(s != 1.0 for s in ref.scales):
                dst.scales = ref.scales
            if ref.offsets and any(o != 0.0 for o in ref.offsets):
                dst.offsets = ref.offsets
            if ref.colorinterp:
                dst.colorinterp = ref.colorinterp
    return dst


def _normalize_func_output(
    raw_out: Any,
    expected_h: int,
    expected_w: int,
) -> np.ndarray:
    """Validate and promote ``func`` output to 3D ``(out_bands, h_pad, w_pad)``."""
    out = np.asarray(raw_out)
    if out.ndim == 2:
        out = out[np.newaxis, :, :]
    elif out.ndim != 3:
        msg = (
            "func must return a 2D (h_pad, w_pad) or 3D "
            f"(out_bands, h_pad, w_pad) array, got {out.ndim}D."
        )
        raise ValueError(msg)
    if out.shape[1] != expected_h or out.shape[2] != expected_w:
        msg = (
            f"func output spatial shape {(out.shape[1], out.shape[2])} does not "
            f"match padded window shape {(expected_h, expected_w)}."
        )
        raise ValueError(msg)
    return out


def _convert_to_cog(
    src_tif: Path,
    dst_cog: Path,
    *,
    compress: str | None,
    blocksize: int,
    overview_resampling: str,
) -> None:
    """Convert an on-disk GeoTIFF to a Cloud-Optimized GeoTIFF."""
    cog_options: dict[str, Any] = {
        "BLOCKSIZE": blocksize,
        "OVERVIEW_RESAMPLING": overview_resampling.upper(),
        "BIGTIFF": "IF_SAFER",
    }
    if compress is not None:
        cog_options["COMPRESS"] = compress.upper()
    rasterio.shutil.copy(src_tif, dst_cog, driver="COG", **cog_options)


def apply_windowed(
    sources: SourceInput,
    output_path: str | Path,
    func: Callable[..., np.ndarray],
    *,
    window_size: int | tuple[int, int] | None = None,
    overlap: int = 0,
    pad_mode: str = "reflect",
    pad_value: int | float | None = None,
    src_nodata: NodataOverride = None,
    nodata_mode: NodataMode = "any",
    nodata_to_nan: bool = False,
    skip_nodata_windows: bool = True,
    align: bool = False,
    resampling: ResamplingInput = Resampling.bilinear,
    dtype: str | np.dtype[Any] | None = None,
    count: int | None = None,
    nodata: int | float | None = None,
    band_descriptions: Sequence[str | None] | None = None,
    cog: bool = True,
    compress: str | None = "deflate",
    blocksize: int = 512,
    overview_resampling: str | None = None,
    overwrite: bool = False,
    func_kwargs: Mapping[str, Any] | None = None,
    progress: Callable[[int, int], Any] | None = None,
) -> Path:
    """Apply a NumPy function over raster windows with optional halo and COG output.

    Streams one or more aligned (or lazily warped) input rasters window-by-window
    without loading entire scenes into memory. Uses clamped reads with explicit
    :func:`numpy.pad` halo padding rather than ``boundless=True``, skips core
    all-NoData windows when requested, writes atomically via a temporary GeoTIFF
    in ``output_path.parent``, and cleans up all open handles and temp files on
    exit or error.

    Parameters
    ----------
    sources : str | Path | Sequence[str | Path] | Mapping[str, str | Path]
        Input raster path(s). A single path passes a 3D array to ``func``; a
        ``Sequence`` passes ``list[np.ndarray]``; a ``Mapping`` passes
        ``dict[str, np.ndarray]``.
    output_path : str | Path
        Destination GeoTIFF or Cloud-Optimized GeoTIFF path. Must not collide
        with any local input path.
    func : Callable[..., np.ndarray]
        Callable receiving the window array(s) plus ``**(func_kwargs or {})``
        and returning a 2D ``(h_pad, w_pad)`` or 3D
        ``(out_bands, h_pad, w_pad)`` array.
    window_size : int | tuple[int, int] | None, optional
        Core processing window size ``(height, width)``. If ``None``, derives
        tile dimensions from the reference raster (defaulting to ``(512, 512)``
        when striped).
    overlap : int, optional
        Non-negative halo width in pixels added around each core window before
        calling ``func`` and stripped before writing, by default ``0``.
    pad_mode : str, optional
        Padding mode passed to :func:`numpy.pad` (e.g. ``"reflect"``,
        ``"edge"``, ``"symmetric"``, ``"constant"``), by default ``"reflect"``.
    pad_value : int | float | None, optional
        Constant fill value used when ``pad_mode="constant"``. Defaults to
        ``NaN`` for floating arrays, ``src_nodata``, or ``0``.
    src_nodata : int | float | Sequence | Mapping | None, optional
        Optional per-input or global override for dataset NoData values.
    nodata_mode : {"any", "all", "ignore"}, optional
        How per-band / per-input invalid pixels combine on the core window:
        ``"any"`` masks if any band/input is invalid, ``"all"`` only if all
        are invalid, and ``"ignore"`` disables NoData masking. Default ``"any"``.
    nodata_to_nan : bool, optional
        If ``True``, converts integer inputs to ``float32`` and replaces input
        NoData values with ``np.nan`` before calling ``func``.
    skip_nodata_windows : bool, optional
        If ``True``, skips calling ``func`` when the entire **core** window is
        invalid under ``nodata_mode``, by default ``True``.
    align : bool, optional
        If ``False``, raises :class:`ValueError` on mismatched CRS, shape, or
        transform. If ``True``, lazily wraps misaligned inputs with
        :class:`rasterio.vrt.WarpedVRT`. Default ``False``.
    resampling : str | Resampling | Sequence | Mapping, optional
        Resampling kernel(s) used when ``align=True``, by default
        ``Resampling.bilinear``.
    dtype : str | np.dtype | None, optional
        Explicit output dtype. If ``None``, inferred from the first non-empty
        window.
    count : int | None, optional
        Explicit output band count. If ``None``, inferred from the first
        non-empty window.
    nodata : int | float | None, optional
        Output NoData sentinel written to the output raster.
    band_descriptions : Sequence[str | None] | None, optional
        Optional output band descriptions matching ``count``.
    cog : bool, optional
        If ``True``, converts the tiled intermediate GeoTIFF to a
        Cloud-Optimized GeoTIFF before atomic replacement, by default ``True``.
    compress : str | None, optional
        Compression codec (e.g. ``"deflate"``, ``"lzw"``), by default
        ``"deflate"``.
    blocksize : int, optional
        Internal tile size in pixels, by default ``512``.
    overview_resampling : str | None, optional
        COG overview resampling method. When ``None``, uses ``"nearest"`` for
        integer/boolean outputs and ``"average"`` for floating-point outputs.
    overwrite : bool, optional
        Whether to overwrite an existing ``output_path``. If ``False`` and the
        file exists, raises :class:`FileExistsError`. Default ``False``.
    func_kwargs : Mapping[str, Any] | None, optional
        Extra keyword arguments forwarded to ``func``.
    progress : Callable[[int, int], Any] | None, optional
        Optional callback invoked as ``progress(completed, total)`` after each
        window.

    Returns
    -------
    Path
        Path to the written output raster.
    """
    mode, keys, paths = _normalize_sources(sources)
    out_path = Path(output_path)

    if not _is_remote_uri(out_path):
        out_resolved = out_path.resolve()
        for src_p in paths:
            if not _is_remote_uri(src_p) and src_p.resolve() == out_resolved:
                msg = f"output_path collides with input source: {src_p}"
                raise ValueError(msg)

    if not overwrite and out_path.exists():
        msg = f"Destination file already exists and overwrite=False: {out_path}"
        raise FileExistsError(msg)

    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
        msg = f"overlap must be a non-negative integer, got {overlap!r}."
        raise ValueError(msg)

    if isinstance(blocksize, bool) or not isinstance(blocksize, int) or blocksize <= 0:
        msg = f"blocksize must be a positive integer, got {blocksize!r}."
        raise ValueError(msg)

    if nodata_mode not in _VALID_NODATA_MODES:
        valid = ", ".join(sorted(_VALID_NODATA_MODES))
        msg = f"Unknown nodata_mode {nodata_mode!r}. Valid options: {valid}."
        raise ValueError(msg)

    if count is not None and (
        isinstance(count, bool) or not isinstance(count, int) or count < 1
    ):
        msg = f"count must be a positive integer or None, got {count!r}."
        raise ValueError(msg)

    if (
        band_descriptions is not None
        and count is not None
        and len(band_descriptions) != count
    ):
        msg = (
            f"Number of band_descriptions ({len(band_descriptions)}) must match "
            f"count ({count})."
        )
        raise ValueError(msg)

    kwargs = dict(func_kwargs) if func_kwargs is not None else {}
    resampling_list = _resolve_per_input_resampling(resampling, mode, keys)

    tmp_tif: Path | None = None
    tmp_cog: Path | None = None
    dst: DatasetWriter | None = None

    try:
        with contextlib.ExitStack() as stack:
            raw_datasets = [stack.enter_context(rasterio.open(p)) for p in paths]
            ref = raw_datasets[0]
            eff_nodatas = _resolve_per_input_nodata(
                src_nodata, mode, keys, raw_datasets
            )

            # CRS validation: disallow mixed None, warn if all None.
            crs_none_flags = [ds.crs is None for ds in raw_datasets]
            if any(crs_none_flags) and not all(crs_none_flags):
                msg = "Mixed CRS detected: some inputs have a CRS and others are None."
                raise ValueError(msg)
            if all(crs_none_flags):
                warnings.warn(
                    "Input raster(s) have no CRS defined; proceeding without "
                    "spatial CRS verification.",
                    UserWarning,
                    stacklevel=2,
                )

            readers: list[DatasetReader | WarpedVRT] = [ref]
            for idx in range(1, len(raw_datasets)):
                ds = raw_datasets[idx]
                same_crs = ds.crs == ref.crs
                same_shape = ds.height == ref.height and ds.width == ref.width
                same_transform = ds.transform.almost_equals(
                    ref.transform, precision=1e-9
                )
                if same_crs and same_shape and same_transform:
                    readers.append(ds)
                    continue

                if not align:
                    msg = (
                        f"Source '{keys[idx]}' ({paths[idx]}) does not match the "
                        f"reference grid (same_crs={same_crs}, "
                        f"same_shape={same_shape}, same_transform={same_transform}). "
                        "Pass align=True to warp lazily via WarpedVRT."
                    )
                    raise ValueError(msg)

                vrt = stack.enter_context(
                    WarpedVRT(
                        ds,
                        crs=ref.crs,
                        transform=ref.transform,
                        height=ref.height,
                        width=ref.width,
                        resampling=resampling_list[idx],
                        src_nodata=eff_nodatas[idx],
                        nodata=eff_nodatas[idx],
                    )
                )
                readers.append(vrt)

            win_h, win_w = _resolve_window_size(window_size, ref)
            windows = [
                Window(
                    col_off,
                    row_off,
                    min(win_w, ref.width - col_off),
                    min(win_h, ref.height - row_off),
                )
                for row_off in range(0, ref.height, win_h)
                for col_off in range(0, ref.width, win_w)
            ]
            total_windows = len(windows)

            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_tif = _make_temp_tiff(out_path.parent)
            if cog:
                tmp_cog = _make_temp_tiff(out_path.parent)

            out_dtype: np.dtype[Any] | None = (
                np.dtype(dtype) if dtype is not None else None
            )
            out_count: int | None = count
            deferred_empty: list[Window] = []

            def _ensure_writer(
                inferred_dtype: np.dtype[Any], inferred_count: int
            ) -> DatasetWriter:
                nonlocal dst, out_dtype, out_count
                if dst is not None:
                    return dst
                out_dtype = out_dtype if out_dtype is not None else inferred_dtype
                out_count = out_count if out_count is not None else inferred_count
                if (
                    band_descriptions is not None
                    and len(band_descriptions) != out_count
                ):
                    msg = (
                        f"Number of band_descriptions ({len(band_descriptions)}) "
                        f"must match output band count ({out_count})."
                    )
                    raise ValueError(msg)
                dst = stack.enter_context(
                    _open_temp_writer(
                        tmp_tif,  # type: ignore[arg-type]
                        ref,
                        out_count=out_count,
                        out_dtype=out_dtype,
                        out_nodata=nodata,
                        blocksize=blocksize,
                        compress=compress,
                        cog=cog,
                        band_descriptions=band_descriptions,
                    )
                )
                if deferred_empty:
                    if np.issubdtype(out_dtype, np.integer) and nodata is None:
                        msg = (
                            "Integer output requires an explicit nodata value "
                            "when masking invalid pixels."
                        )
                        raise ValueError(msg)
                    fill_val: int | float = (
                        nodata
                        if nodata is not None
                        else float("nan")
                        if np.issubdtype(out_dtype, np.floating)
                        else 0
                    )
                    for empty_win in deferred_empty:
                        ew = int(empty_win.width)
                        eh = int(empty_win.height)
                        empty_arr = np.full(
                            (out_count, eh, ew),
                            fill_val,
                            dtype=out_dtype,
                        )
                        dst.write(empty_arr, window=empty_win)
                    deferred_empty.clear()
                return dst

            for w_idx, win in enumerate(windows, start=1):
                col_off = int(win.col_off)
                row_off = int(win.row_off)
                w = int(win.width)
                h = int(win.height)

                # Desired padded coordinates & clamped source read bounds.
                r0 = row_off - overlap
                r1 = row_off + h + overlap
                c0 = col_off - overlap
                c1 = col_off + w + overlap

                read_r0 = max(0, r0)
                read_r1 = min(ref.height, r1)
                read_c0 = max(0, c0)
                read_c1 = min(ref.width, c1)

                pad_top = read_r0 - r0
                pad_bottom = r1 - read_r1
                pad_left = read_c0 - c0
                pad_right = c1 - read_c1

                read_win = Window(
                    read_c0,
                    read_r0,
                    read_c1 - read_c0,
                    read_r1 - read_r0,
                )

                # Core slice relative to the clamped read array.
                core_r0 = row_off - read_r0
                core_c0 = col_off - read_c0

                raw_padded_arrays: list[np.ndarray] = []
                core_invalid_masks: list[np.ndarray] = []

                for reader, nd in zip(readers, eff_nodatas, strict=True):
                    arr = reader.read(window=read_win)
                    core_slice = arr[:, core_r0 : core_r0 + h, core_c0 : core_c0 + w]
                    core_invalid_masks.append(
                        _reduce_core_invalid(core_slice, nd, nodata_mode)
                    )
                    if nodata_to_nan:
                        inv_read = _compute_invalid_mask(arr, nd)
                        if not np.issubdtype(arr.dtype, np.floating):
                            arr = arr.astype(np.float32, copy=True)
                        else:
                            arr = arr.astype(arr.dtype, copy=True)
                        arr[inv_read] = np.nan
                    padded = _pad_array(
                        arr,
                        pad_top,
                        pad_bottom,
                        pad_left,
                        pad_right,
                        pad_mode=pad_mode,
                        pad_value=pad_value,
                        eff_nodata=nd,
                    )
                    raw_padded_arrays.append(padded)

                core_invalid = _combine_invalid_masks(core_invalid_masks, nodata_mode)

                if (
                    skip_nodata_windows
                    and nodata_mode != "ignore"
                    and bool(np.all(core_invalid))
                ):
                    if (
                        dst is not None
                        and out_dtype is not None
                        and out_count is not None
                    ):
                        if np.issubdtype(out_dtype, np.integer) and nodata is None:
                            msg = (
                                "Integer output requires an explicit nodata value "
                                "when masking invalid pixels."
                            )
                            raise ValueError(msg)
                        fill_val = (
                            nodata
                            if nodata is not None
                            else float("nan")
                            if np.issubdtype(out_dtype, np.floating)
                            else 0
                        )
                        dst.write(
                            np.full((out_count, h, w), fill_val, dtype=out_dtype),
                            window=win,
                        )
                    else:
                        deferred_empty.append(win)
                    if progress is not None:
                        progress(w_idx, total_windows)
                    continue

                if mode == "single":
                    func_arg: Any = raw_padded_arrays[0]
                elif mode == "sequence":
                    func_arg = raw_padded_arrays
                else:
                    func_arg = dict(zip(keys, raw_padded_arrays, strict=True))

                expected_h = h + 2 * overlap
                expected_w = w + 2 * overlap
                out_padded = _normalize_func_output(
                    func(func_arg, **kwargs),
                    expected_h,
                    expected_w,
                )

                if overlap > 0:
                    out_core = out_padded[:, overlap:-overlap, overlap:-overlap]
                else:
                    out_core = out_padded

                writer = _ensure_writer(out_core.dtype, int(out_core.shape[0]))
                assert out_dtype is not None and out_count is not None

                if int(out_core.shape[0]) != out_count:
                    msg = (
                        f"func returned {out_core.shape[0]} bands on window "
                        f"{w_idx}, expected {out_count}."
                    )
                    raise ValueError(msg)

                out_to_write = np.asarray(out_core, dtype=out_dtype)
                if nodata_mode != "ignore" and bool(np.any(core_invalid)):
                    if np.issubdtype(out_dtype, np.integer) and nodata is None:
                        msg = (
                            "Integer output requires an explicit nodata value "
                            "when masking invalid pixels."
                        )
                        raise ValueError(msg)
                    fill_val = nodata if nodata is not None else float("nan")
                    out_to_write = out_to_write.copy()
                    out_to_write[:, core_invalid] = fill_val

                writer.write(out_to_write, window=win)
                if progress is not None:
                    progress(w_idx, total_windows)

            if dst is None:
                if out_dtype is None or out_count is None:
                    msg = (
                        "All windows were skipped as NoData; cannot infer output "
                        "dtype/count. Provide explicit dtype and count or set "
                        "skip_nodata_windows=False."
                    )
                    raise ValueError(msg)
                if np.issubdtype(out_dtype, np.integer) and nodata is None:
                    msg = (
                        "Integer output requires an explicit nodata value when "
                        "all windows are NoData."
                    )
                    raise ValueError(msg)
                _ensure_writer(out_dtype, out_count)

            # Writer & readers are closed cleanly when ExitStack exits here.
            assert out_dtype is not None

        if cog:
            assert tmp_cog is not None
            eff_ov = (
                overview_resampling
                if overview_resampling is not None
                else _default_overview_resampling(out_dtype)
            )
            _convert_to_cog(
                tmp_tif,
                tmp_cog,
                compress=compress,
                blocksize=blocksize,
                overview_resampling=eff_ov,
            )
            os.replace(tmp_cog, out_path)
            tmp_cog = None
        else:
            os.replace(tmp_tif, out_path)
            tmp_tif = None

        return out_path
    finally:
        for leftover in (tmp_tif, tmp_cog):
            if leftover is not None:
                with contextlib.suppress(FileNotFoundError):
                    leftover.unlink()

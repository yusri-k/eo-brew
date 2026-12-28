"""Windowed raster inference with probability, uncertainty, and COG export."""

from __future__ import annotations

import contextlib
import math
import tempfile
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
import rasterio
import rasterio.shutil
from rasterio.windows import Window
from sklearn.pipeline import Pipeline

from eo_brew.io import RasterData
from eo_brew.ml.extract import RasterInput
from eo_brew.ml.model import RasterModel

ProbaDtype: TypeAlias = Literal["float32", "uint8"]
UncertaintyMethod: TypeAlias = Literal["margin", "least_confidence", "entropy"]

_VALID_PROBA_DTYPES = frozenset({"float32", "uint8"})
_VALID_UNCERTAINTY_METHODS = frozenset({"margin", "least_confidence", "entropy"})


def _is_remote_uri(path: str | Path) -> bool:
    """Return ``True`` for GDAL virtual or URL-style URIs."""
    s = str(path)
    return s.startswith("/vsi") or "://" in s


def _resolve_regression_ensemble(estimator: Any) -> tuple[Any, Any | None]:
    """Unwrap an optional ``Pipeline`` and validate a tree/bagging ensemble."""
    transformer: Any | None = None
    final_est = estimator
    if isinstance(estimator, Pipeline):
        final_est = estimator.steps[-1][1]
        if len(estimator.steps) > 1:
            transformer = estimator[:-1]

    estimators = getattr(final_est, "estimators_", None)
    if estimators is None or len(estimators) == 0:
        msg = (
            "Regression uncertainty requires an ensemble estimator with "
            f"'estimators_' (e.g. RandomForestRegressor), got "
            f"{type(final_est).__name__}."
        )
        raise TypeError(msg)
    if isinstance(estimators, np.ndarray) and estimators.ndim != 1:
        msg = (
            "Regression uncertainty requires independent base estimators "
            f"(1D estimators_), got {type(final_est).__name__}."
        )
        raise TypeError(msg)
    return final_est, transformer


def _compute_regression_uncertainty(
    final_est: Any,
    transformer: Any | None,
    x_valid: np.ndarray,
) -> np.ndarray:
    """Compute per-pixel standard deviation across ensemble base estimators."""
    x_in = transformer.transform(x_valid) if transformer is not None else x_valid
    sub_estimators = final_est.estimators_
    if hasattr(final_est, "estimators_features_"):
        preds = np.stack(
            [
                np.asarray(tree.predict(x_in[:, feat_idx]), dtype=np.float64)
                for tree, feat_idx in zip(
                    sub_estimators,
                    final_est.estimators_features_,
                    strict=True,
                )
            ],
            axis=0,
        )
    else:
        preds = np.stack(
            [
                np.asarray(tree.predict(x_in), dtype=np.float64)
                for tree in sub_estimators
            ],
            axis=0,
        )
    return np.std(preds, axis=0).astype(np.float32)


def _compute_classification_uncertainty(
    proba: np.ndarray,
    method: UncertaintyMethod,
) -> np.ndarray:
    """Compute classification uncertainty in ``[0, 1]`` (**higher = more uncertain**).

    Always operates on unquantized floating-point probabilities ``proba`` of
    shape ``(n_pixels, n_classes)``.

    - ``"least_confidence"``: ``1 - max(p)``
    - ``"margin"``: ``1 - (p_(1) - p_(2))`` (top-1 minus top-2 probability)
    - ``"entropy"``: normalized Shannon entropy ``-sum(p * log(p)) / log(K)``
      (guarded at ``p == 0``; returns ``0.0`` if ``K < 2``).
    """
    n_pixels, n_classes = proba.shape
    p = np.asarray(proba, dtype=np.float64)

    if method == "least_confidence":
        uncert = 1.0 - np.max(p, axis=1)
        return np.clip(uncert, 0.0, 1.0).astype(np.float32)

    if n_classes < 2:
        return np.zeros(n_pixels, dtype=np.float32)

    if method == "margin":
        p_sorted = np.sort(p, axis=1)
        margin = p_sorted[:, -1] - p_sorted[:, -2]
        uncert = 1.0 - margin
        return np.clip(uncert, 0.0, 1.0).astype(np.float32)

    # method == "entropy"
    positive = p > 0.0
    safe_p = np.where(positive, p, 1.0)
    ent = -np.sum(np.where(positive, p * np.log(safe_p), 0.0), axis=1) / math.log(
        n_classes
    )
    return np.clip(ent, 0.0, 1.0).astype(np.float32)


def _window_valid_mask(
    block: np.ndarray,
    src_nodata: int | float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return raw 3D block array and 2D boolean mask of pixels valid in all bands."""
    if isinstance(block, np.ma.MaskedArray):
        masked_any = np.any(np.ma.getmaskarray(block), axis=0)
        raw = np.asarray(block.data)
    else:
        raw = np.asarray(block)
        masked_any = np.zeros(raw.shape[1:], dtype=bool)

    valid = ~masked_any
    if np.issubdtype(raw.dtype, np.floating):
        valid &= np.all(np.isfinite(raw), axis=0)

    if src_nodata is not None and not (
        isinstance(src_nodata, (float, np.floating)) and math.isnan(float(src_nodata))
    ):
        valid &= ~np.any(raw == src_nodata, axis=0)

    return raw, valid


def _convert_to_cog(
    src_tif: Path,
    dst_cog: Path,
    *,
    compress: str | None,
    blocksize: int = 512,
) -> None:
    """Convert an on-disk GeoTIFF to a Cloud-Optimized GeoTIFF via GDAL COG driver."""
    cog_options: dict[str, Any] = {
        "BLOCKSIZE": blocksize,
        "OVERVIEW_RESAMPLING": "NEAREST",
        "BIGTIFF": "IF_SAFER",
    }
    if compress is not None:
        cog_options["COMPRESS"] = compress
    rasterio.shutil.copy(src_tif, dst_cog, driver="COG", **cog_options)


def _check_path_collisions(
    input_path: Path | None,
    outputs: dict[str, Path | None],
) -> None:
    """Raise ``ValueError`` if any output path collides with input or another output."""
    seen: dict[Path, str] = {}
    if input_path is not None and not _is_remote_uri(input_path):
        seen[input_path.resolve()] = "input raster"

    for label, target in outputs.items():
        if target is None or _is_remote_uri(target):
            continue
        resolved = target.resolve()
        if resolved in seen:
            msg = f"Output path '{label}' ({target}) collides with '{seen[resolved]}'."
            raise ValueError(msg)
        seen[resolved] = label


def predict_to_raster(
    model: RasterModel,
    raster: RasterInput,
    out_path: str | Path,
    *,
    block_size: int = 512,
    nodata: int | float | None = None,
    proba_path: str | Path | None = None,
    proba_dtype: ProbaDtype = "float32",
    proba_nodata: int | float | None = None,
    uncertainty_path: str | Path | None = None,
    uncertainty_method: UncertaintyMethod = "margin",
    compress: str | None = "DEFLATE",
    cog: bool = False,
    overwrite: bool = True,
) -> Path:
    """Predict a fitted :class:`RasterModel` over a raster in memory-safe windows.

    When ``raster`` is a file path, pixels are streamed window-by-window via
    ``rasterio.open`` without loading the entire raster into RAM. Optionally
    writes per-class probability rasters (``float32`` or quantized ``uint8``
    0–100%), single-band prediction uncertainty rasters (computed from
    unquantized ``float32`` probabilities inside the same inference pass), and
    Cloud-Optimized GeoTIFFs (``cog=True``).

    Parameters
    ----------
    model : RasterModel
        Fitted model returned by :func:`eo_brew.ml.fit_from_vector`.
    raster : str | Path | RasterData
        Input feature raster stack with ``count == model.n_features``.
    out_path : str | Path
        Destination path for the main prediction raster (``int32`` for
        classification, ``float32`` for regression).
    block_size : int, optional
        Window tile size in pixels (``>= 1``), by default ``512``.
    nodata : int | float | None, optional
        Output NoData value. Defaults to ``-9999`` (classification) or
        ``-9999.0`` (regression).
    proba_path : str | Path | None, optional
        Optional path to write multi-band class probabilities (classification
        models with ``predict_proba`` only).
    proba_dtype : {"float32", "uint8"}, optional
        Storage dtype for ``proba_path``. ``"float32"`` (default) stores raw
        probabilities in ``[0.0, 1.0]``. ``"uint8"`` quantizes via
        ``np.rint(np.clip(proba, 0.0, 1.0) * 100).astype(np.uint8)`` with
        default ``nodata=255`` and tags bands as integer percent (``0-100``).
    proba_nodata : int | float | None, optional
        Optional NoData override for ``proba_path``. Defaults to ``255`` when
        ``proba_dtype="uint8"``, or ``aux_nodata`` when ``"float32"``.
    uncertainty_path : str | Path | None, optional
        Optional path to write a single-band ``float32`` uncertainty raster.
        For classification (**higher = more uncertain** in ``[0, 1]``),
        computed from unquantized ``float32`` probabilities using
        ``uncertainty_method``. For regression, cross-estimator standard
        deviation for ensembles with ``estimators_``.
    uncertainty_method : {"margin", "least_confidence", "entropy"}, optional
        Classification uncertainty metric (**higher = more uncertain**):

        - ``"margin"`` *(default)*: ``1 - (p_(1) - p_(2))``
        - ``"least_confidence"``: ``1 - max(p)``
        - ``"entropy"``: normalized Shannon entropy
          ``-sum(p * log(p)) / log(K)``
    compress : str | None, optional
        Compression codec for GeoTIFF/COG outputs, by default ``"DEFLATE"``.
    cog : bool, optional
        If ``True``, converts output GeoTIFFs to Cloud-Optimized GeoTIFFs on
        disk via a temporary directory, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite existing output files. Raises
        :class:`FileExistsError` if ``False`` and any output exists.

    Returns
    -------
    Path
        Path to the written main prediction raster.
    """
    if isinstance(block_size, bool) or block_size < 1:
        msg = f"block_size must be an integer >= 1, got {block_size!r}."
        raise ValueError(msg)

    if proba_dtype not in _VALID_PROBA_DTYPES:
        valid_pd = ", ".join(sorted(_VALID_PROBA_DTYPES))
        msg = f"Unknown proba_dtype {proba_dtype!r}. Valid options: {valid_pd}."
        raise ValueError(msg)

    if uncertainty_method not in _VALID_UNCERTAINTY_METHODS:
        valid_um = ", ".join(sorted(_VALID_UNCERTAINTY_METHODS))
        msg = (
            f"Unknown uncertainty_method {uncertainty_method!r}. "
            f"Valid options: {valid_um}."
        )
        raise ValueError(msg)

    need_proba = proba_path is not None
    need_uncertainty = uncertainty_path is not None

    if need_proba:
        if model.task != "classification":
            msg = "proba_path is only supported for classification models."
            raise ValueError(msg)
        if not hasattr(model.estimator, "predict_proba"):
            msg = (
                f"Estimator {type(model.estimator).__name__} does not support "
                "predict_proba()."
            )
            raise ValueError(msg)

    reg_ensemble: tuple[Any, Any | None] | None = None
    if need_uncertainty:
        if model.task == "classification":
            if not hasattr(model.estimator, "predict_proba"):
                msg = (
                    f"Estimator {type(model.estimator).__name__} does not support "
                    "predict_proba() for classification uncertainty."
                )
                raise ValueError(msg)
        else:
            reg_ensemble = _resolve_regression_ensemble(model.estimator)

    out_main = Path(out_path)
    out_proba = Path(proba_path) if proba_path is not None else None
    out_uncert = Path(uncertainty_path) if uncertainty_path is not None else None

    input_path = Path(raster) if isinstance(raster, (str, Path)) else None
    _check_path_collisions(
        input_path,
        {
            "out_path": out_main,
            "proba_path": out_proba,
            "uncertainty_path": out_uncert,
        },
    )

    for target in (out_main, out_proba, out_uncert):
        if target is not None and not overwrite and target.exists():
            msg = f"Destination file already exists and overwrite=False: {target}"
            raise FileExistsError(msg)

    for target in (out_main, out_proba, out_uncert):
        if target is not None:
            target.parent.mkdir(parents=True, exist_ok=True)

    is_nan_nodata = (
        nodata is not None
        and isinstance(nodata, (float, np.floating))
        and math.isnan(float(nodata))
    )

    if model.task == "classification":
        if is_nan_nodata:
            msg = "NaN nodata is not valid for int32 classification predictions."
            raise ValueError(msg)
        pred_dtype = "int32"
        pred_np_dtype: np.dtype[Any] = np.dtype(np.int32)
        pred_nodata: int | float = int(nodata) if nodata is not None else -9999
        aux_nodata: float = -9999.0
    else:
        pred_dtype = "float32"
        pred_np_dtype = np.dtype(np.float32)
        pred_nodata = float(nodata) if nodata is not None else -9999.0
        aux_nodata = float("nan") if is_nan_nodata else float(pred_nodata)

    eff_proba_nodata: int | float
    if proba_dtype == "uint8":
        proba_np_dtype: np.dtype[Any] = np.dtype(np.uint8)
        eff_proba_nodata = int(proba_nodata) if proba_nodata is not None else 255
    else:
        proba_np_dtype = np.dtype(np.float32)
        eff_proba_nodata = (
            float(proba_nodata) if proba_nodata is not None else aux_nodata
        )

    proba_descriptions: list[str] = []
    proba_count = 0
    if need_proba:
        est_classes = getattr(model.estimator, "classes_", None)
        if est_classes is not None:
            proba_count = len(est_classes)
            for code in est_classes:
                if model.code_to_class is not None and int(code) in model.code_to_class:
                    base_name = str(model.code_to_class[int(code)])
                else:
                    base_name = str(code)
                proba_descriptions.append(
                    f"{base_name} (0-100%)" if proba_dtype == "uint8" else base_name
                )
        elif model.classes is not None:
            proba_count = len(model.classes)
            proba_descriptions = [
                f"{cls} (0-100%)" if proba_dtype == "uint8" else str(cls)
                for cls in model.classes
            ]
        else:
            msg = "Classification model does not expose class labels for proba_path."
            raise ValueError(msg)

    with contextlib.ExitStack() as stack:
        src_ds: Any | None = None
        src_mem: RasterData | None = None
        if isinstance(raster, RasterData):
            src_mem = raster
            count = raster.count
            height = raster.height
            width = raster.width
            crs = raster.crs
            transform = raster.transform
            src_nodata = raster.nodata
        elif isinstance(raster, (str, Path)):
            src_ds = stack.enter_context(rasterio.open(raster))
            count = int(src_ds.count)
            height = int(src_ds.height)
            width = int(src_ds.width)
            crs = src_ds.crs
            transform = src_ds.transform
            src_nodata = src_ds.nodata
        else:
            msg = f"Expected str, Path, or RasterData, got {type(raster).__name__}."
            raise TypeError(msg)

        if count != model.n_features:
            msg = (
                f"Input raster has {count} bands, but model expects "
                f"{model.n_features} features."
            )
            raise ValueError(msg)

        if cog:
            tmpdir = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            write_main = tmpdir / "pred.tif"
            write_proba = tmpdir / "proba.tif" if out_proba is not None else None
            write_uncert = tmpdir / "uncert.tif" if out_uncert is not None else None
            write_compress: str | None = None
        else:
            write_main = out_main
            write_proba = out_proba
            write_uncert = out_uncert
            write_compress = compress

        base_profile: dict[str, Any] = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "crs": crs,
            "transform": transform,
        }
        if write_compress is not None:
            base_profile["compress"] = write_compress

        pred_profile = {
            **base_profile,
            "count": 1,
            "dtype": pred_dtype,
            "nodata": pred_nodata,
        }
        dst_main = stack.enter_context(rasterio.open(write_main, "w", **pred_profile))
        dst_main.set_band_description(1, "prediction")

        dst_proba: Any | None = None
        if write_proba is not None:
            proba_profile = {
                **base_profile,
                "count": proba_count,
                "dtype": str(proba_np_dtype),
                "nodata": eff_proba_nodata,
            }
            dst_proba = stack.enter_context(
                rasterio.open(write_proba, "w", **proba_profile)
            )
            if proba_dtype == "uint8":
                dst_proba.update_tags(proba_scale="0-100", proba_units="percent")
            for band_idx, desc in enumerate(proba_descriptions, start=1):
                dst_proba.set_band_description(band_idx, desc)
                if proba_dtype == "uint8":
                    dst_proba.update_tags(band_idx, units="percent (0-100)")

        dst_uncert: Any | None = None
        if write_uncert is not None:
            uncert_profile = {
                **base_profile,
                "count": 1,
                "dtype": "float32",
                "nodata": aux_nodata,
            }
            dst_uncert = stack.enter_context(
                rasterio.open(write_uncert, "w", **uncert_profile)
            )
            dst_uncert.set_band_description(1, "uncertainty")
            if model.task == "classification":
                dst_uncert.update_tags(
                    uncertainty_method=uncertainty_method,
                    uncertainty_direction="higher_is_more_uncertain",
                )

        for row_off in range(0, height, block_size):
            win_h = min(block_size, height - row_off)
            for col_off in range(0, width, block_size):
                win_w = min(block_size, width - col_off)
                window = Window(col_off, row_off, win_w, win_h)

                if src_ds is not None:
                    block = src_ds.read(window=window)
                else:
                    assert src_mem is not None
                    block = src_mem.data[
                        :,
                        row_off : row_off + win_h,
                        col_off : col_off + win_w,
                    ]

                raw_block, valid_mask = _window_valid_mask(block, src_nodata)

                pred_win = np.full((1, win_h, win_w), pred_nodata, dtype=pred_np_dtype)
                proba_win = (
                    np.full(
                        (proba_count, win_h, win_w),
                        eff_proba_nodata,
                        dtype=proba_np_dtype,
                    )
                    if dst_proba is not None
                    else None
                )
                uncert_win = (
                    np.full((1, win_h, win_w), aux_nodata, dtype=np.float32)
                    if dst_uncert is not None
                    else None
                )

                if np.any(valid_mask):
                    x_extracted = raw_block[:, valid_mask].T
                    x_dtype = (
                        np.float64 if x_extracted.dtype == np.float64 else np.float32
                    )
                    x_valid = np.ascontiguousarray(x_extracted, dtype=x_dtype)

                    preds = model.estimator.predict(x_valid)
                    pred_win[0, valid_mask] = np.asarray(preds, dtype=pred_np_dtype)

                    if model.task == "classification" and (
                        proba_win is not None or uncert_win is not None
                    ):
                        # Always compute uncertainty from unquantized float32 proba.
                        proba_f32 = np.asarray(
                            model.estimator.predict_proba(x_valid),
                            dtype=np.float32,
                        )
                        if uncert_win is not None:
                            uncert_win[0, valid_mask] = (
                                _compute_classification_uncertainty(
                                    proba_f32, uncertainty_method
                                )
                            )
                        if proba_win is not None:
                            if proba_dtype == "uint8":
                                proba_out = np.rint(
                                    np.clip(proba_f32, 0.0, 1.0) * 100.0
                                ).astype(np.uint8)
                            else:
                                proba_out = proba_f32
                            proba_win[:, valid_mask] = proba_out.T
                    elif uncert_win is not None and reg_ensemble is not None:
                        final_est, transformer = reg_ensemble
                        uncert_win[0, valid_mask] = _compute_regression_uncertainty(
                            final_est,
                            transformer,
                            x_valid,
                        )

                dst_main.write(pred_win, window=window)
                if dst_proba is not None and proba_win is not None:
                    dst_proba.write(proba_win, window=window)
                if dst_uncert is not None and uncert_win is not None:
                    dst_uncert.write(uncert_win, window=window)

        # Flush and close GeoTIFF writers before converting to COG on disk
        dst_main.close()
        if dst_proba is not None:
            dst_proba.close()
        if dst_uncert is not None:
            dst_uncert.close()

        if cog:
            _convert_to_cog(write_main, out_main, compress=compress)
            if out_proba is not None and write_proba is not None:
                _convert_to_cog(write_proba, out_proba, compress=compress)
            if out_uncert is not None and write_uncert is not None:
                _convert_to_cog(write_uncert, out_uncert, compress=compress)

    return out_main

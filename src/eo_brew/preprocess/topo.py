"""Vectorized topographic illumination correction utilities."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from eo_brew._internal import (
    RasterInput,
    check_overwrite,
    load_raster,
    save_raster_output,
)
from eo_brew.io.raster import RasterData
from eo_brew.spatial.terrain import (
    _compute_slope_aspect_f64,
    _extract_band_and_nodata_mask,
)

_VALID_METHODS = frozenset({"cosine", "c", "minnaert", "scs+c"})
_EPS = 1e-10


def _validate_solar_angles(
    sun_zenith: float, sun_azimuth: float
) -> tuple[float, float]:
    """Validate solar angles (degrees) and return ``(zenith_rad, azimuth_rad)``."""
    if not math.isfinite(sun_zenith) or not (0.0 <= sun_zenith < 90.0):
        msg = f"sun_zenith must be in [0.0, 90.0) degrees, got {sun_zenith!r}."
        raise ValueError(msg)
    if not math.isfinite(sun_azimuth):
        msg = f"sun_azimuth must be a finite number in degrees, got {sun_azimuth!r}."
        raise ValueError(msg)
    return math.radians(float(sun_zenith)), math.radians(float(sun_azimuth) % 360.0)


def _fit_linear_ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    """Fit ``y = intercept + slope * x`` via OLS; return None if ill-posed."""
    if x.size < 2:
        return None
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    denom = float(np.dot(dx, dx))
    if denom < 1e-12:
        return None
    slope = float(np.dot(dx, y - y_mean)) / denom
    intercept = y_mean - slope * x_mean
    if not (math.isfinite(intercept) and math.isfinite(slope)):
        return None
    return intercept, slope


def compute_illumination(
    dem: RasterInput,
    sun_zenith: float,
    sun_azimuth: float,
    *,
    z_factor: float = 1.0,
) -> np.ndarray:
    """Compute the cosine of the local solar incidence angle (``cos_i``).

    Uses ``cos_i = cos(sz) * cos(slope) + sin(sz) * sin(slope) * cos(sa - aspect)``.

    Parameters
    ----------
    dem : str | Path | RasterData
        Single-band digital elevation model with a projected CRS.
    sun_zenith : float
        Solar zenith angle in degrees within ``[0.0, 90.0)``.
    sun_azimuth : float
        Solar azimuth angle in degrees measured clockwise from North
        (normalized modulo 360).
    z_factor : float, optional
        Vertical scaling factor for elevation gradients, by default ``1.0``.

    Returns
    -------
    np.ndarray
        2D ``float32`` illumination factor clipped to ``[-1.0, 1.0]`` with
        ``NaN`` preserved at nodata pixels.
    """
    sz_rad, sa_rad = _validate_solar_angles(sun_zenith, sun_azimuth)
    dem_raster = load_raster(dem)
    slope, aspect, _ = _compute_slope_aspect_f64(dem_raster, z_factor=z_factor)

    cos_i = math.cos(sz_rad) * np.cos(slope) + (
        math.sin(sz_rad) * np.sin(slope) * np.cos(sa_rad - aspect)
    )
    cos_i = np.clip(cos_i, -1.0, 1.0)
    return cos_i.astype(np.float32)


def topo_correct(
    raster: RasterInput,
    dem: RasterInput,
    sun_zenith: float,
    sun_azimuth: float,
    *,
    method: str = "scs+c",
    min_cos_i: float = 0.05,
    mask: np.ndarray | None = None,
    z_factor: float = 1.0,
    out_path: str | Path | None = None,
    cog: bool = False,
    overwrite: bool = True,
) -> RasterData:
    """Apply topographic illumination correction to a multi-band raster.

    Parameters
    ----------
    raster : str | Path | RasterData
        Input optical/reflectance raster aligned to ``dem``.
    dem : str | Path | RasterData
        Single-band projected DEM sharing the exact grid (``crs``, ``transform``,
        ``height``, and ``width``) of ``raster``.
    sun_zenith : float
        Solar zenith angle in degrees within ``[0.0, 90.0)``.
    sun_azimuth : float
        Solar azimuth angle in degrees measured clockwise from North.
    method : str, optional
        Correction algorithm (case-insensitive): ``"cosine"``, ``"c"``,
        ``"minnaert"``, or ``"scs+c"``, by default ``"scs+c"``.
    min_cos_i : float, optional
        Minimum illumination threshold ``(> 0.0)`` required to correct a pixel
        and include it in empirical parameter fitting, by default ``0.05``.
        Valid pixels in deep shadow (``cos_i < min_cos_i``) or with undefined
        terrain gradients retain their original reflectance values to prevent
        division-by-zero blowups.
    mask : np.ndarray | None, optional
        Optional 2D boolean array of shape ``(height, width)`` restricting the
        pixels used to estimate empirical parameters (``c`` or ``k``).
    z_factor : float, optional
        Vertical scaling factor for DEM gradients, by default ``1.0``.
    out_path : str | Path | None, optional
        If provided, writes the corrected raster to disk.
    cog : bool, optional
        If ``True`` and ``out_path`` is provided, writes a Cloud-Optimized
        GeoTIFF via :func:`eo_brew.io.write_cog`, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        Topographically corrected 3D ``float32`` raster with updated profile
        metadata and preserved ``descriptions``.
    """
    check_overwrite(out_path, overwrite)
    method_key = method.strip().lower()
    if method_key not in _VALID_METHODS:
        valid = ", ".join(sorted(_VALID_METHODS))
        msg = f"Unknown topographic correction method {method!r}. Valid: {valid}."
        raise ValueError(msg)

    if not math.isfinite(min_cos_i) or min_cos_i <= 0.0:
        msg = f"min_cos_i must be a positive finite number, got {min_cos_i!r}."
        raise ValueError(msg)

    sz_rad, sa_rad = _validate_solar_angles(sun_zenith, sun_azimuth)
    src_raster = load_raster(raster)
    dem_raster = load_raster(dem)

    if (
        src_raster.height != dem_raster.height
        or src_raster.width != dem_raster.width
        or src_raster.crs != dem_raster.crs
        or src_raster.transform != dem_raster.transform
    ):
        msg = (
            "raster and dem grids do not match (height, width, crs, and transform "
            "must be identical). Align them first using "
            "eo_brew.io.align_to_reference."
        )
        raise ValueError(msg)

    sample_user_mask: np.ndarray | None = None
    if mask is not None:
        mask_arr = np.asarray(mask)
        if mask_arr.ndim != 2 or mask_arr.shape != (
            src_raster.height,
            src_raster.width,
        ):
            msg = (
                f"mask must be a 2D array with shape "
                f"({src_raster.height}, {src_raster.width}), got {mask_arr.shape}."
            )
            raise ValueError(msg)
        if mask_arr.dtype.kind != "b":
            msg = f"mask must have boolean dtype, got {mask_arr.dtype!s}."
            raise ValueError(msg)
        sample_user_mask = mask_arr

    slope, aspect, dem_nodata_mask = _compute_slope_aspect_f64(
        dem_raster,
        z_factor=z_factor,
    )
    cos_sz = math.cos(sz_rad)
    cos_slope = np.cos(slope)
    cos_i = cos_sz * cos_slope + math.sin(sz_rad) * np.sin(slope) * np.cos(
        sa_rad - aspect
    )
    cos_i = np.clip(cos_i, -1.0, 1.0)
    cos_i_ok = np.isfinite(cos_i) & (cos_i >= min_cos_i)

    out_data = np.empty(src_raster.shape, dtype=np.float32)
    out_nodata_fill = (
        np.float32(src_raster.nodata)
        if src_raster.nodata is not None
        else np.float32(np.nan)
    )

    for band_idx in range(src_raster.count):
        band_f64, band_nodata_mask = _extract_band_and_nodata_mask(
            src_raster.data[band_idx],
            src_raster.nodata,
        )
        out_nodata_mask = band_nodata_mask | dem_nodata_mask
        correctable = (~out_nodata_mask) & cos_i_ok
        sample_mask = (
            correctable & sample_user_mask
            if sample_user_mask is not None
            else correctable
        )

        corrected = band_f64.copy()

        if method_key == "cosine":
            corrected[correctable] = band_f64[correctable] * (
                cos_sz / cos_i[correctable]
            )
        elif method_key in ("c", "scs+c"):
            fit = _fit_linear_ols(cos_i[sample_mask], band_f64[sample_mask])
            if fit is not None:
                intercept_a, slope_b = fit
                if abs(slope_b) >= _EPS:
                    c_param = intercept_a / slope_b
                    denom = cos_i + c_param
                    safe = correctable & (np.abs(denom) >= _EPS)
                    if method_key == "c":
                        corrected[safe] = band_f64[safe] * (
                            (cos_sz + c_param) / denom[safe]
                        )
                    else:
                        corrected[safe] = band_f64[safe] * (
                            (cos_slope[safe] * cos_sz + c_param) / denom[safe]
                        )
        elif method_key == "minnaert":
            minnaert_sample = sample_mask & (band_f64 > 0.0)
            if np.count_nonzero(minnaert_sample) >= 2:
                x_log = np.log(cos_i[minnaert_sample] / cos_sz)
                y_log = np.log(band_f64[minnaert_sample])
                fit = _fit_linear_ols(x_log, y_log)
                if fit is not None:
                    _, k_param = fit
                    factor = np.power(cos_sz / cos_i[correctable], k_param)
                    updated = band_f64[correctable] * factor
                    finite_updated = np.where(
                        np.isfinite(updated),
                        updated,
                        band_f64[correctable],
                    )
                    corrected[correctable] = finite_updated

        band_f32 = corrected.astype(np.float32)
        band_f32[out_nodata_mask] = out_nodata_fill
        out_data[band_idx] = band_f32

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
        nodata=src_raster.nodata,
    )

    result = RasterData(
        data=out_data,
        profile=out_profile,
        crs=src_raster.crs,
        transform=src_raster.transform,
        nodata=src_raster.nodata,
        descriptions=src_raster.descriptions,
    )

    save_raster_output(result, out_path, cog=cog, overwrite=overwrite)
    return result

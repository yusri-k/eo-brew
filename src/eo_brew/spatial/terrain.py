"""Vectorized terrain derivative computation (slope and aspect) from DEMs."""

from __future__ import annotations

import math

import numpy as np

from eo_brew._internal import RasterInput, load_raster
from eo_brew.io.raster import RasterData


def _extract_band_and_nodata_mask(
    band: np.ndarray,
    nodata: int | float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a float64 2D array (with NaN at nodata) and a boolean nodata mask."""
    if isinstance(band, np.ma.MaskedArray):
        mask = np.array(np.ma.getmaskarray(band), dtype=bool, copy=True)
        arr = np.asarray(band.data, dtype=np.float64).copy()
    else:
        arr = np.asarray(band, dtype=np.float64).copy()
        mask = np.zeros(arr.shape, dtype=bool)

    mask |= np.isnan(arr)
    if nodata is not None:
        nodata_f = float(nodata)
        if not math.isnan(nodata_f):
            mask |= arr == nodata_f

    arr[mask] = np.nan
    return arr, mask


def _validate_dem(dem: RasterData, z_factor: float) -> None:
    """Validate DEM band count, CRS projection, spatial size, and z_factor."""
    if dem.count != 1:
        msg = f"DEM must be a single-band raster (count == 1), got {dem.count} bands."
        raise ValueError(msg)
    if dem.crs is not None and dem.crs.is_geographic:
        msg = (
            "DEM must use a projected CRS with linear horizontal units (e.g., meters), "
            f"not geographic CRS {dem.crs.to_string()!r}. "
            "Reproject the DEM first using eo_brew.io.align_to_reference."
        )
        raise ValueError(msg)
    if dem.height < 2 or dem.width < 2:
        msg = (
            "DEM must be at least 2x2 pixels to compute elevation gradients, "
            f"got shape ({dem.height}, {dem.width})."
        )
        raise ValueError(msg)
    if not math.isfinite(z_factor) or z_factor <= 0.0:
        msg = f"z_factor must be a positive finite number, got {z_factor!r}."
        raise ValueError(msg)


def _compute_slope_aspect_f64(
    dem_raster: RasterData,
    *,
    z_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute slope, aspect (float64 radians), and DEM nodata mask."""
    _validate_dem(dem_raster, z_factor)

    elev, nodata_mask = _extract_band_and_nodata_mask(
        dem_raster.data[0],
        dem_raster.nodata,
    )
    elev_scaled = elev * float(z_factor)

    dx, dy = dem_raster.res
    dz_drow, dz_dcol = np.gradient(elev_scaled, dy, dx)

    # Convert row/col derivatives into physical East (x) and North (y) derivatives.
    # For standard north-up rasters (transform.a > 0, transform.e < 0):
    #   dz_dx = +dz_dcol (increases East), dz_dy = -dz_drow (increases North).
    dz_dx = dz_dcol if dem_raster.transform.a >= 0 else -dz_dcol
    dz_dy = -dz_drow if dem_raster.transform.e <= 0 else dz_drow

    slope = np.arctan(np.hypot(dz_dx, dz_dy))

    # Downslope direction vector is (-dz_dx, -dz_dy); azimuth clockwise from North.
    aspect = np.mod(np.arctan2(-dz_dx, -dz_dy), 2.0 * np.pi)
    aspect = np.where(aspect >= 2.0 * np.pi, 0.0, aspect)

    slope[nodata_mask] = np.nan
    aspect[nodata_mask] = np.nan
    return slope, aspect, nodata_mask


def compute_slope_aspect(
    dem: RasterInput,
    *,
    z_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute terrain slope and aspect from a single-band projected DEM.

    Parameters
    ----------
    dem : str | Path | RasterData
        Single-band digital elevation model with a projected CRS.
    z_factor : float, optional
        Vertical scaling factor multiplied into elevation values before
        computing gradients (e.g. unit conversion), by default ``1.0``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(slope, aspect)`` as 2D ``float32`` arrays with ``NaN`` at nodata
        pixels. ``slope`` is in radians ``[0, pi/2]`` and ``aspect`` is the
        downslope azimuth in radians ``[0, 2*pi)`` measured clockwise from North
        (North=``0``, East=``pi/2``, South=``pi``, West=``3*pi/2``).
    """
    dem_raster = load_raster(dem)
    slope_f64, aspect_f64, _ = _compute_slope_aspect_f64(
        dem_raster,
        z_factor=z_factor,
    )
    slope = slope_f64.astype(np.float32)
    aspect = aspect_f64.astype(np.float32)
    two_pi_f32 = np.float32(2.0 * np.pi)
    aspect = np.where(aspect >= two_pi_f32, np.float32(0.0), aspect)
    return slope, aspect

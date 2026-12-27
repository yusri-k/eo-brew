"""Terrain derivatives, focal/zonal stats, post-processing, and vectorization."""

from eo_brew.spatial.focal import focal_stats
from eo_brew.spatial.postprocess import majority_filter, sieve_classes
from eo_brew.spatial.terrain import compute_slope_aspect
from eo_brew.spatial.vector import polygonize_raster
from eo_brew.spatial.zonal import zonal_stats

__all__ = [
    "compute_slope_aspect",
    "focal_stats",
    "zonal_stats",
    "sieve_classes",
    "majority_filter",
    "polygonize_raster",
]

"""Cloud-native raster I/O, grid alignment, clipping, mosaicking, and stacking."""

from eo_brew.io.align import align_rasters, align_to_reference
from eo_brew.io.mosaic import clip_raster, mosaic_rasters
from eo_brew.io.raster import RasterData, is_cog, read_raster, write_cog, write_raster
from eo_brew.io.stack import stack_rasters
from eo_brew.io.windowed import apply_windowed
from eo_brew.io.xarray_bridge import from_xarray, to_xarray

__all__ = [
    "RasterData",
    "read_raster",
    "write_raster",
    "write_cog",
    "is_cog",
    "to_xarray",
    "from_xarray",
    "align_to_reference",
    "align_rasters",
    "clip_raster",
    "mosaic_rasters",
    "stack_rasters",
    "apply_windowed",
]

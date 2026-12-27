"""Remote sensing preprocessing utilities such as alignment and corrections."""

from eo_brew.preprocess.align import align_rasters, align_to_reference
from eo_brew.preprocess.calc import band_math, normalized_difference
from eo_brew.preprocess.change import (
    ThematicChangeResult,
    change_vector_analysis,
    hist_match,
    thematic_change,
)
from eo_brew.preprocess.composite import stack_rasters, temporal_composite
from eo_brew.preprocess.focal import focal_stats
from eo_brew.preprocess.mask import (
    apply_mask,
    mask_landsat_qa,
    mask_sentinel2_scl,
    scale_reflectance,
)
from eo_brew.preprocess.spatial import clip_raster, mosaic_rasters
from eo_brew.preprocess.topo import (
    compute_illumination,
    compute_slope_aspect,
    topo_correct,
)
from eo_brew.preprocess.transform import PCAResult, normalize_raster, raster_pca
from eo_brew.preprocess.zonal import zonal_stats

__all__ = [
    "align_to_reference",
    "align_rasters",
    "compute_slope_aspect",
    "compute_illumination",
    "topo_correct",
    "apply_mask",
    "mask_sentinel2_scl",
    "mask_landsat_qa",
    "scale_reflectance",
    "band_math",
    "normalized_difference",
    "normalize_raster",
    "PCAResult",
    "raster_pca",
    "hist_match",
    "change_vector_analysis",
    "ThematicChangeResult",
    "thematic_change",
    "clip_raster",
    "mosaic_rasters",
    "stack_rasters",
    "temporal_composite",
    "zonal_stats",
    "focal_stats",
]

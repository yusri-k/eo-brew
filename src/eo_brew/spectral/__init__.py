"""Band-level algebra, spectral indices, and spectral transformations (PCA)."""

from eo_brew.spectral.calc import band_math, normalized_difference
from eo_brew.spectral.pca import PCAResult, raster_pca
from eo_brew.spectral.similarity import raster_similarity
from eo_brew.spectral.unmix import spectral_unmix

__all__ = [
    "band_math",
    "normalized_difference",
    "PCAResult",
    "raster_pca",
    "raster_similarity",
    "spectral_unmix",
]

"""Spatial-aware machine learning utilities for remote sensing workflows."""

from eo_brew.ml.cluster import ClusterResult, unsupervised_cluster
from eo_brew.ml.confusion import (
    ConfusionMatrix,
    OlofssonResult,
    confusion_matrix,
    plot_confusion_matrix,
)
from eo_brew.ml.cv import compute_metrics, spatial_block_cv, spatial_block_groups
from eo_brew.ml.extract import SampleData, extract_samples
from eo_brew.ml.model import RasterModel, fit_from_vector
from eo_brew.ml.predict import predict_to_raster
from eo_brew.ml.validate import ValidationResult, validate_map

__all__ = [
    "SampleData",
    "extract_samples",
    "spatial_block_groups",
    "spatial_block_cv",
    "compute_metrics",
    "RasterModel",
    "fit_from_vector",
    "predict_to_raster",
    "ConfusionMatrix",
    "confusion_matrix",
    "plot_confusion_matrix",
    "OlofssonResult",
    "ValidationResult",
    "validate_map",
    "ClusterResult",
    "unsupervised_cluster",
]

# eo-brew

An ergonomic, lightweight Python toolkit for remote sensing preprocessing and spatial-aware machine learning.

[![CI](https://github.com/yusri-k/eo-brew/actions/workflows/ci.yml/badge.svg)](https://github.com/yusri-k/eo-brew/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-MkDocs%20Material-009688?logo=materialformkdocs&logoColor=white)](https://yusri-k.github.io/eo-brew/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yusri-k/eo-brew/blob/main/examples/quickstart_colab.ipynb)

---

## Why `eo-brew`?

- **Lightweight, pre-built wheels & lazy imports** — Built on `numpy`, `scipy`, `rasterio`, `scikit-learn`, and `geopandas` with no PyTorch/TensorFlow bloat or brittle system GDAL compilation (`xarray`/`rioxarray` stay strictly optional). Top-level `import eo_brew` loads all 6 submodules lazily (PEP 562) so heavy libraries stay unloaded until accessed.
- **Clean 6-module architecture** — Flat, single-level namespaces (`io`, `preprocess`, `spectral`, `temporal`, `spatial`, `ml`) separating grid I/O, scene calibration, spectral feature engineering, multi-date change analysis, spatial/vector operations, and spatial-aware ML.
- **Spatial-aware ML & memory-safe inference** — Built-in Spatial Block Cross-Validation prevents spatial data leakage, while windowed inference, PCA, and clustering handle large scenes without exhausting RAM.
- **Cloud-native COG ready** — Consistent `cog=True` Cloud-Optimized GeoTIFF export across raster I/O, preprocessing utilities, and windowed ML outputs, with built-in `is_cog` verification.

## Key Features (6 Modules, 56 Public Exports)

| Module | Purpose | Public API |
| :--- | :--- | :--- |
| **`eo_brew.io`** | GeoTIFF/COG I/O, alignment, clipping, mosaicking, stacking, windowed apply & lazy `xarray` bridge | `RasterData`, `read_raster`, `write_raster`, `write_cog`, `is_cog`, `to_xarray`, `from_xarray`, `align_to_reference`, `align_rasters`, `clip_raster`, `mosaic_rasters`, `stack_rasters`, `apply_windowed` |
| **`eo_brew.preprocess`** | Cloud/QA masking, reflectance scaling, terrain illumination, normalization, histogram matching, SAR speckle filtering & DOS1 haze correction | `apply_mask`, `mask_sentinel2_scl`, `mask_landsat_qa`, `scale_reflectance`, `compute_illumination`, `topo_correct`, `normalize_raster`, `hist_match`, `speckle_filter`, `dos_correct` |
| **`eo_brew.spectral`** | Safe AST band math, normalized differences, windowed PCA (with loadings), embedding similarity & spectral unmixing | `band_math`, `normalized_difference`, `PCAResult`, `raster_pca`, `raster_similarity`, `spectral_unmix` |
| **`eo_brew.temporal`** | Cloud-free multi-date compositing, CVA, thematic change matrices & temporal gap-filling interpolation | `temporal_composite`, `change_vector_analysis`, `ThematicChangeResult`, `thematic_change`, `interpolate_time_series` |
| **`eo_brew.spatial`** | Terrain derivatives, focal texture, zonal stats, post-processing & polygonization | `compute_slope_aspect`, `focal_stats`, `zonal_stats`, `sieve_classes`, `majority_filter`, `polygonize_raster` |
| **`eo_brew.ml`** | Sample extraction, Spatial Block CV, training, windowed prediction, validation, Olofsson (2014) CI & clustering | `SampleData`, `extract_samples`, `spatial_block_groups`, `spatial_block_cv`, `compute_metrics`, `RasterModel`, `fit_from_vector`, `predict_to_raster`, `ConfusionMatrix`, `confusion_matrix`, `plot_confusion_matrix`, `OlofssonResult`, `ValidationResult`, `validate_map`, `ClusterResult`, `unsupervised_cluster` |

## Installation

Install `eo-brew` directly from GitHub:

```bash
pip install git+https://github.com/yusri-k/eo-brew.git
```

With optional `xarray` / `rioxarray` interoperability:

```bash
pip install "eo-brew[xarray] @ git+https://github.com/yusri-k/eo-brew.git"
```

For local development, testing, and building documentation:

```bash
git clone https://github.com/yusri-k/eo-brew.git
cd eo-brew
pip install -e ".[dev,xarray,docs]"
```

## Quickstart

```python
import eo_brew as eb

# 1. Align multi-resolution inputs to a 10 m Sentinel-2 grid
s2, scl, dem = eb.io.align_rasters(
    ["s2_10m.tif", "scl_20m.tif", "dem_30m.tif"],
    reference="s2_10m.tif",
    resampling=["bilinear", "nearest", "bilinear"],
)

# 2. Mask clouds/shadows, scale PB04 reflectance, and apply SCS+C terrain correction
s2_masked = eb.preprocess.mask_sentinel2_scl(s2, scl, nodata=0)
s2_sr = eb.preprocess.scale_reflectance(
    s2_masked, sensor="sentinel2_pb04", nodata=-9999.0
)
s2_topo = eb.preprocess.topo_correct(
    s2_sr,
    dem,
    sun_zenith=38.0,
    sun_azimuth=135.0,
    method="scs+c",
)

# 3. Engineer spectral indices and local texture features
s2_idx = eb.spectral.band_math(
    s2_topo,
    {"NDVI": "(B8 - B4) / (B8 + B4)", "NDMI": "(B8 - B11) / (B8 + B11)"},
    append=True,
    clip=(-1.0, 1.0),
)
s2_ready = eb.spatial.focal_stats(
    s2_idx,
    stats=["mean", "std"],
    size=3,
    bands=["B8"],
    append=True,
    out_path="s2_ready.tif",
    cog=True,
)

# 4. Train a spatial-aware Random Forest regressor with Spatial Block CV
model = eb.ml.fit_from_vector(
    s2_ready,
    "carbon_plots.gpkg",
    target_col="agb_ton_ha",
    cv="spatial_block",
    n_splits=5,
    block_size=240.0,
)
print(model.cv_summary)

# 5. Stream windowed predictions + ensemble uncertainty directly to Cloud-Optimized GeoTIFFs
eb.ml.predict_to_raster(
    model,
    "s2_ready.tif",
    "agb_cog.tif",
    block_size=512,
    uncertainty_path="agb_uncertainty_cog.tif",
    cog=True,
)
assert eb.io.is_cog("agb_cog.tif")
```

## Interactive Demo & Documentation

- **Google Colab Demo:** Run the self-contained end-to-end forestry workflow in your browser via [examples/quickstart_colab.ipynb](https://colab.research.google.com/github/yusri-k/eo-brew/blob/main/examples/quickstart_colab.ipynb) (no external downloads required).
- **Full Documentation & API Reference:** [https://yusri-k.github.io/eo-brew/](https://yusri-k.github.io/eo-brew/)
- **Roadmap & Interoperability Recipes:** See [ROADMAP.md](ROADMAP.md) for shipped capabilities, planned backlog items, and STAC/GeoFM/SAR/GBDT recipes.

*(Optional/lazy dependencies: `xarray`/`rioxarray` via `eo-brew[xarray]`, `matplotlib` for `plot_confusion_matrix`, `pandas` for DataFrame exporters, and `scipy` lazy-imported inside `spectral_unmix` and `interpolate_time_series(method="pchip")`.)*

## License

MIT License © 2026 [Yusri Khoirurrizqi](https://github.com/yusri-k) — see [LICENSE](LICENSE) for details.

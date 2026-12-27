# Changelog

All notable changes to `eo-brew` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-27

Initial public release of `eo-brew` — a lightweight, cloud-native Python toolkit
for remote sensing preprocessing and spatial-aware machine learning, organized
into a clean 6-module architecture (`io`, `preprocess`, `spectral`, `temporal`,
`spatial`, `ml`) with PEP 562 lazy submodule loading and pre-built binary wheels
only (`numpy`, `scipy`, `rasterio`, `scikit-learn`, and `geopandas`).

### Added

#### `eo_brew.io` — GeoTIFF/COG I/O, Grid Alignment, Clipping, Mosaicking & Stacking
- `RasterData`: Strict 3D `(count, height, width)` in-memory raster container
  with derived `count`, `height`, `width`, `shape`, `res`, and `bounds` properties.
- `read_raster`, `write_raster`, `write_cog`, `is_cog`: GeoTIFF and GDAL
  Cloud-Optimized GeoTIFF (COG) I/O supporting band subsets, windowed reads,
  masked arrays, GDAL virtual paths, and automatic parent directory creation.
- `to_xarray`, `from_xarray`: Lazy-imported optional `xarray`/`rioxarray` bridge
  installed via `pip install "eo-brew[xarray] @ git+https://github.com/yusri-k/eo-brew.git"`.
- `align_to_reference`, `align_rasters`: Multi-resolution and multi-CRS grid
  harmonization with per-raster resampling kernels.
- `clip_raster`, `mosaic_rasters`, `stack_rasters`: AOI clipping, multi-tile
  mosaicking (`"first"`, `"last"`, `"min"`, `"max"`, `"mean"`, optional
  `match_hist=True`), and multi-raster band stacking with COG export.

#### `eo_brew.preprocess` — Scene Cleaning & Radiometric / Terrain Calibration
- **Cloud Masking & Scaling:** `apply_mask`, `mask_sentinel2_scl`,
  `mask_landsat_qa`, and `scale_reflectance` (Sentinel-2 L2A, PB04, Landsat C2
  presets, and custom scale/offset).
- **Topographic Correction:** `compute_illumination` and `topo_correct`
  (`"cosine"`, `"c"`, `"minnaert"`, `"scs+c"`).
- **Normalization & Radiometric Matching:** Per-band `normalize_raster`
  (`"zscore"`, `"minmax"`, `"percentile"`) and exact empirical CDF `hist_match`.

#### `eo_brew.spectral` — Band Math & Spectral Transformations
- **Universal Band Math:** Safe AST-evaluated `band_math` (no `eval()`) with
  expression chaining and callable support, plus `normalized_difference`.
- **Windowed PCA:** Memory-safe two-pass windowed `raster_pca` and `PCAResult`.

#### `eo_brew.temporal` — Multi-Date Compositing & Change Detection
- **Compositing:** Cloud-free `temporal_composite` (`"median"`, `"mean"`,
  `"min"`, `"max"`, `"std"`, `"percentile"`).
- **Change Detection:** `change_vector_analysis` (2-band & N-band CVA) and
  `thematic_change` (`ThematicChangeResult` with pixel/hectare transition
  matrices and lookup codes).

#### `eo_brew.spatial` — Terrain, Neighborhood/Zonal Stats, Post-Processing & Vectorization
- **Terrain & Texture:** `compute_slope_aspect` and NoData-safe C-speed
  `focal_stats` (`"square"` / `"circle"` footprints).
- **Zonal Summaries:** Overlap-accurate, window-based `zonal_stats` (continuous
  stats + dynamic percentiles and categorical hectare areas).
- **Post-Classification & Vector Export:** C-speed vectorized `sieve_classes`,
  `majority_filter`, and categorical `polygonize_raster` (`.gpkg` / `.geojson`).

#### `eo_brew.ml` — Spatial-Aware Machine Learning
- **Sampling & Spatial CV:** `SampleData`, `extract_samples` (points & polygons
  with auto-reprojection and per-geometry subsampling), `spatial_block_groups`,
  `spatial_block_cv` (`StratifiedGroupKFold` / `GroupKFold`), and `compute_metrics`.
- **Training & Windowed Inference:** `RasterModel`, `fit_from_vector` (any
  `scikit-learn` estimator or `Pipeline`), and memory-safe block-wise
  `predict_to_raster` with `proba_path`, `uncertainty_path`, and `cog=True`.
- **Validation & Unsupervised Clustering:** `ValidationResult`, `validate_map`
  (confusion matrix, PA/UA, OA/Kappa/F1, R²/RMSE/MAE/bias/rRMSE), `ClusterResult`,
  and windowed `unsupervised_cluster` (`KMeans` / `MiniBatchKMeans`).

#### Documentation, Packaging & Demo
- MkDocs Material documentation site with automated `mkdocstrings` API reference
  deployed to GitHub Pages (`https://yusri-k.github.io/eo-brew/`).
- Self-contained Google Colab quickstart notebook (`examples/quickstart_colab.ipynb`)
  showcasing the full 6-module forestry workflow.
- GitHub Actions CI (`ruff`, `mypy` with NumPy stubs, Python 3.10–3.12 test
  matrix, wheel/sdist build) and manual-dispatch PyPI publish workflow.

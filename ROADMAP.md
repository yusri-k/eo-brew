# `eo-brew` Roadmap

This roadmap tracks implemented features currently on `main` (56 public exports across 6 flat modules) separately from planned backlog work and out-of-core interoperability recipes.

## Shipped on `main`

- [x] **I/O, Grid Management & Windowing (`eo_brew.io` — 13 exports)**
  - `RasterData`, `read_raster`, `write_raster`, `write_cog`, `is_cog`
  - `align_to_reference`, `align_rasters`, `clip_raster`, `mosaic_rasters`, `stack_rasters`
  - `apply_windowed` (clamped halo padding, NoData modes, lazy `WarpedVRT`, atomic COG output)
  - Optional lazy `xarray`/`rioxarray` bridge (`to_xarray`, `from_xarray`)
- [x] **Preprocessing & Calibration (`eo_brew.preprocess` — 10 exports)**
  - Cloud/QA masking & scaling (`apply_mask`, `mask_sentinel2_scl`, `mask_landsat_qa`, `scale_reflectance`)
  - Terrain illumination & correction (`compute_illumination`, `topo_correct`: `cosine`, `c`, `minnaert`, `scs+c`)
  - Per-band normalization & CDF matching (`normalize_raster`, `hist_match`)
  - Pure-NumPy SAR speckle filtering (`speckle_filter`: linear-power Lee & Frost)
  - Two-pass global DOS1 haze subtraction (`dos_correct`)
- [x] **Spectral Math, PCA & Unmixing (`eo_brew.spectral` — 6 exports)**
  - Safe AST band algebra (`band_math`, `normalized_difference`)
  - Memory-safe windowed PCA with loadings & variance exporters (`PCAResult`, `raster_pca`)
  - Windowed embedding/spectral similarity (`raster_similarity`: `cosine`, `cosine_distance`, `euclidean`)
  - Windowed NNLS/FCLS linear spectral unmixing (`spectral_unmix`, lazy `scipy`)
- [x] **Temporal Compositing & Change (`eo_brew.temporal` — 5 exports)**
  - Cloud-free multi-date compositing (`temporal_composite`)
  - Change Vector Analysis (`change_vector_analysis`)
  - Thematic transition matrices (`ThematicChangeResult`, `thematic_change`)
  - Windowed gap-filling interpolation (`interpolate_time_series`: `linear`, `nearest`, lazy `pchip`)
- [x] **Spatial Analysis & Vectorization (`eo_brew.spatial` — 6 exports)**
  - Terrain derivatives (`compute_slope_aspect`)
  - NoData-safe focal texture & window-based zonal stats (`focal_stats`, `zonal_stats`)
  - Categorical post-processing (`sieve_classes`, `majority_filter`)
  - Raster-to-vector polygonization (`polygonize_raster`)
- [x] **Spatial-Aware ML & Validation (`eo_brew.ml` — 16 exports)**
  - Vector sample extraction with pixel-space erosion & stratified sampling (`SampleData`, `extract_samples`)
  - Spatial Block Cross-Validation & metrics (`spatial_block_groups`, `spatial_block_cv`, `compute_metrics`)
  - Training & windowed prediction with `uint8` probabilities and uncertainty (`RasterModel`, `fit_from_vector`, `predict_to_raster`)
  - Remote-sensing confusion matrix (`rows=map, cols=reference`), lazy plotting, & Olofsson (2014) area-adjusted CIs (`ConfusionMatrix`, `confusion_matrix`, `plot_confusion_matrix`, `OlofssonResult`, `ValidationResult`, `validate_map`)
  - Windowed unsupervised clustering (`ClusterResult`, `unsupervised_cluster`)

## Planned Backlog

- [ ] **PyPI Release (`v0.1.0`)**: Publish wheel + sdist via Trusted Publishing (OIDC) once API stability is finalized.
- [ ] **Phenology & Time-Series Smoothing Recipes**: Documented harmonic/Savitzky-Golay smoothing helpers on top of `apply_windowed`.
- [ ] **Area-of-Applicability (AOA) / Extrapolation Diagnostics**: Dissimilarity index for spatial prediction reliability.
- [ ] **Expanded `rasterio` Compatibility**: Replace deprecated `ref.is_tiled` check in `eo_brew.io.windowed`.

## Out-of-Core Interoperability Recipes (External Ecosystem)

`eo-brew` intentionally stays lightweight without bundling heavy dependencies. The following workflows are designed to compose cleanly with external tools:

- **STAC Discovery & Loading (`pystac-client` / `odc-stac`)**: Query Sentinel-2 / Landsat / Sentinel-1 catalogs externally, export COGs or `xarray.DataArray`s, and pass directly into `eo_brew.io.from_xarray` or `eo_brew.io.apply_windowed`.
- **GeoFM Embeddings**: Compute 64–128 band foundation-model embeddings externally and use `eo_brew.spectral.raster_similarity`, `eo_brew.spectral.raster_pca`, or `eo_brew.ml.fit_from_vector` for downstream mapping.
- **SAR SLC / InSAR / Terrain Flattening**: Perform radiometric terrain flattening, geocoding, or SLC coherence via external tools (e.g., ESA SNAP, `eo_tools`, ISCE), then apply `eo_brew.preprocess.speckle_filter` and downstream ML.
- **GBDT & GEOBIA**: Pass `xgboost` / `lightgbm` scikit-learn wrappers straight into `eo_brew.ml.fit_from_vector`, or combine external segmentation polygons with `eo_brew.spatial.zonal_stats`.

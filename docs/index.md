# eo-brew

**Lightweight, cloud-native Python toolkit for remote sensing preprocessing and spatial-aware machine learning.**

[![CI](https://github.com/yusri-k/eo-brew/actions/workflows/ci.yml/badge.svg)](https://github.com/yusri-k/eo-brew/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yusri-k/eo-brew/blob/main/examples/quickstart_colab.ipynb)

```bash
pip install git+https://github.com/yusri-k/eo-brew.git
```

---

## Core Modules (56 Public Exports)

| Module | What It Does | Guide |
| :--- | :--- | :--- |
| **`eo_brew.io`** (13) | GeoTIFF & Cloud-Optimized GeoTIFF (COG) I/O, strict 3D `RasterData` container, alignment (`align_to_reference`, `align_rasters`), clipping (`clip_raster`), mosaicking (`mosaic_rasters`), stacking (`stack_rasters`), generic halo-padded windowing (`apply_windowed`), and lazy `xarray`/`rioxarray` bridge. | [I/O, Alignment & Stacking](guide/io.md) |
| **`eo_brew.preprocess`** (10) | Cloud/QA masking, surface reflectance scaling, solar illumination & topographic correction (`cosine`, `c`, `minnaert`, `scs+c`), per-band normalization, CDF histogram matching, pure-NumPy SAR speckle filtering (`speckle_filter`), and two-pass global DOS1 haze subtraction (`dos_correct`). | [Preprocessing & Calibration](guide/preprocess.md) |
| **`eo_brew.spectral`** (6) | Universal safe AST band math (`band_math`), normalized differences (`normalized_difference`), windowed PCA with loadings (`raster_pca`, `PCAResult`), embedding/spectral similarity (`raster_similarity`), and windowed NNLS/FCLS unmixing (`spectral_unmix`). | [Spectral Math & PCA](guide/spectral.md) |
| **`eo_brew.temporal`** (5) | Cloud-free multi-date compositing (`temporal_composite`), Change Vector Analysis (`change_vector_analysis`), thematic change transition matrices (`thematic_change`, `ThematicChangeResult`), and windowed gap-filling interpolation (`interpolate_time_series`). | [Temporal Compositing & Change](guide/temporal.md) |
| **`eo_brew.spatial`** (6) | DEM terrain derivatives (`compute_slope_aspect`), NoData-safe focal texture statistics (`focal_stats`), window-based zonal statistics (`zonal_stats`), C-speed categorical post-processing (`sieve_classes`, `majority_filter`), and raster-to-vector polygonization (`polygonize_raster`). | [Spatial Analysis & Vectorization](guide/spatial.md) |
| **`eo_brew.ml`** (16) | Vector sample extraction (pixel-space erosion & stratified sampling), Spatial Block CV, `scikit-learn` training (`fit_from_vector`), windowed prediction with probabilities & uncertainty (`predict_to_raster`), `ConfusionMatrix` + Olofsson (2014) area-adjusted validation (`validate_map`), and windowed unsupervised clustering (`unsupervised_cluster`). | [Spatial-Aware ML](guide/ml.md) |

## Design Principles

- **Lightweight pre-built wheels & lazy submodules** — Depends only on `numpy`, `scipy`, `rasterio`, `scikit-learn`, and `geopandas`; top-level `import eo_brew` loads submodules lazily (PEP 562) so heavy libraries stay unloaded until needed.
- **Spatial integrity by default** — Enforces grid/CRS consistency, prevents spatial cross-validation leakage via spatial blocking, and never mutates input arrays or profiles.
- **Cloud-native ready** — Consistent `cog=True` Cloud-Optimized GeoTIFF export across raster writers, preprocessing tools, and windowed ML inference.

!!! tip "Try it in your browser"
    Launch the self-contained Central Kalimantan forestry demo notebook in [Google Colab](https://colab.research.google.com/github/yusri-k/eo-brew/blob/main/examples/quickstart_colab.ipynb), or jump to [Getting Started](getting-started.md).

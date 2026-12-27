# eo-brew

**Lightweight, cloud-native Python toolkit for remote sensing preprocessing and spatial-aware machine learning**, inspired by R's `RStoolbox`.

[![CI](https://github.com/yusri-k/eo-brew/actions/workflows/ci.yml/badge.svg)](https://github.com/yusri-k/eo-brew/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yusri-k/eo-brew/blob/main/examples/quickstart_colab.ipynb)

```bash
pip install git+https://github.com/yusri-k/eo-brew.git
```

---

## Core Modules

| Module | What It Does | Guide |
| :--- | :--- | :--- |
| **`eo_brew.io`** | GeoTIFF & Cloud-Optimized GeoTIFF (COG) I/O, strict 3D `RasterData` container, multi-raster alignment (`align_to_reference`, `align_rasters`), AOI clipping (`clip_raster`), mosaicking (`mosaic_rasters`), layer stacking (`stack_rasters`), and optional lazy `xarray`/`rioxarray` bridge. | [I/O, Alignment & Stacking](guide/io.md) |
| **`eo_brew.preprocess`** | Scene cleaning and radiometric/terrain calibration: custom, Sentinel-2 SCL, and Landsat C2 QA masking, surface reflectance scaling, solar illumination & topographic correction (`cosine`, `c`, `minnaert`, `scs+c`), per-band normalization, and empirical CDF histogram matching. | [Preprocessing & Calibration](guide/preprocess.md) |
| **`eo_brew.spectral`** | Universal safe AST band math (`band_math`), normalized difference helper (`normalized_difference`), and memory-safe windowed Principal Component Analysis (`raster_pca`, `PCAResult`). | [Spectral Math & PCA](guide/spectral.md) |
| **`eo_brew.temporal`** | Cloud-free multi-date compositing (`temporal_composite`), Change Vector Analysis (`change_vector_analysis`), and categorical thematic change detection with transition matrices (`thematic_change`, `ThematicChangeResult`). | [Temporal Compositing & Change](guide/temporal.md) |
| **`eo_brew.spatial`** | DEM terrain derivatives (`compute_slope_aspect`), NoData-safe focal texture statistics (`focal_stats`), window-based zonal statistics (`zonal_stats`), C-speed categorical post-processing (`sieve_classes`, `majority_filter`), and raster-to-vector polygonization (`polygonize_raster`). | [Spatial Analysis & Vectorization](guide/spatial.md) |
| **`eo_brew.ml`** | Vector sample extraction, Spatial Block Cross-Validation, `scikit-learn` training (`fit_from_vector`), memory-safe windowed raster inference with probabilities & uncertainty, independent map validation (`validate_map`), and windowed unsupervised clustering (`unsupervised_cluster`). | [Spatial-Aware ML](guide/ml.md) |

## Design Principles

- **Lightweight pre-built wheels & lazy submodules** — Depends only on `numpy`, `scipy`, `rasterio`, `scikit-learn`, and `geopandas`; top-level `import eo_brew` loads submodules lazily (PEP 562) so heavy libraries stay unloaded until needed.
- **Spatial integrity by default** — Enforces grid/CRS consistency, prevents spatial cross-validation leakage via spatial blocking, and never mutates input arrays or profiles.
- **Cloud-native ready** — Consistent `cog=True` Cloud-Optimized GeoTIFF export across raster writers, preprocessing tools, and windowed ML inference.

!!! tip "Try it in your browser"
    Launch the self-contained Central Kalimantan forestry demo notebook in [Google Colab](https://colab.research.google.com/github/yusri-k/eo-brew/blob/main/examples/quickstart_colab.ipynb), or jump to [Getting Started](getting-started.md).

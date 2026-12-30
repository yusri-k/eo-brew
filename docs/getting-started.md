# Getting Started

## Installation

`eo-brew` requires **Python 3.10+** and uses only pre-built binary wheels for its core dependencies (`numpy`, `scipy`, `rasterio`, `scikit-learn`, `geopandas`).

### Core package (from GitHub)

```bash
pip install git+https://github.com/yusri-k/eo-brew.git
```

### Optional & lazy-imported dependencies

`eo-brew` keeps top-level `import eo_brew` fast by lazily loading all 6 submodules (PEP 562) and lazily importing heavier helpers only when called:

- **`xarray` / `rioxarray`** (optional extra for `eb.io.to_xarray` / `eb.io.from_xarray`):

```bash
pip install "eo-brew[xarray] @ git+https://github.com/yusri-k/eo-brew.git"
```

- **`matplotlib`** (optional, lazy-imported inside `eb.ml.plot_confusion_matrix`).
- **`pandas`** (optional, lazy-imported inside `ConfusionMatrix.to_dataframe()` and `PCAResult.loadings_dataframe()`; already installed transitively via `geopandas`).
- **`scipy`** (core dep, lazy-imported inside `eb.spectral.spectral_unmix` and `eb.temporal.interpolate_time_series(method="pchip")` so `import eo_brew` never loads it).

### Development & documentation setup

```bash
git clone https://github.com/yusri-k/eo-brew.git
cd eo-brew
pip install -e ".[dev,xarray,docs]"
```

---

## The `RasterData` Container

All in-memory raster operations in `eo-brew` exchange [`RasterData`](api/io.md) objects:

- `data`: 3D `np.ndarray` (or `np.ma.MaskedArray`) with shape `(count, height, width)`.
- `profile`: Rasterio-compatible metadata dictionary.
- `crs` & `transform`: Coordinate reference system (`rasterio.crs.CRS | None`) and affine geotransform (`rasterio.Affine`).
- `nodata` & `descriptions`: NoData sentinel value and per-band names tuple.
- Derived properties: `count`, `height`, `width`, `shape`, `res`, and `bounds`.

Most functions across `eo_brew.io`, `eo_brew.preprocess`, `eo_brew.spectral`, `eo_brew.temporal`, `eo_brew.spatial`, and `eo_brew.ml` accept either a file path (`str | Path`) or a `RasterData` object directly.

---

## End-to-End Example

```python
import eo_brew as eb

# 1. Align multi-resolution Sentinel-2, SCL, and DEM layers to the 10 m grid
s2, scl, dem = eb.io.align_rasters(
    ["s2_10m.tif", "scl_20m.tif", "dem_30m.tif"],
    reference="s2_10m.tif",
    resampling=["bilinear", "nearest", "bilinear"],
)

# 2. Mask clouds/shadows, scale PB04 reflectance, and apply SCS+C terrain correction
s2_clean = eb.preprocess.mask_sentinel2_scl(s2, scl, nodata=0)
s2_sr = eb.preprocess.scale_reflectance(
    s2_clean, sensor="sentinel2_pb04", nodata=-9999.0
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

# 4. Train a spatial-aware regression model using Spatial Block Cross-Validation
model = eb.ml.fit_from_vector(
    s2_ready,
    "carbon_plots.gpkg",
    target_col="agb_ton_ha",
    cv="spatial_block",
    n_splits=5,
    block_size=240.0,
)
print(model.cv_summary)

# 5. Run windowed inference and export outputs as Cloud-Optimized GeoTIFFs
eb.ml.predict_to_raster(
    model,
    "s2_ready.tif",
    "agb_cog.tif",
    block_size=512,
    uncertainty_path="agb_uncertainty_cog.tif",
    cog=True,
)
```

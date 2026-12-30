# I/O, Alignment & Stacking

The `eo_brew.io` module provides GeoTIFF and Cloud-Optimized GeoTIFF (COG) I/O, multi-raster alignment, AOI clipping, multi-tile mosaicking, layer stacking, and an optional lazy bridge to `xarray`/`rioxarray`.

## Reading Rasters

`read_raster` always returns a 3D `(count, height, width)` [`RasterData`](../api/io.md) container, even when reading a single band. It passes paths directly to `rasterio.open`, so GDAL virtual paths (such as `/vsicurl/` or `/vsis3/`) work out of the box.

```python
from rasterio.windows import Window
import eo_brew as eb

# Read all bands
r = eb.io.read_raster("scene.tif")
print(r.shape, r.res, r.bounds, r.descriptions)

# Read selected 1-based bands as a MaskedArray
nir_swir = eb.io.read_raster("scene.tif", bands=[2, 3], masked=True)

# Read a spatial window (transform, height, and width update automatically)
subset = eb.io.read_raster("scene.tif", window=Window(0, 0, 256, 256))
```

## Writing GeoTIFFs & COGs

`write_raster` accepts 2D `(height, width)` or 3D `(count, height, width)` arrays (including `MaskedArray`), automatically creates parent directories, and never mutates the caller's `profile`.

```python
# Standard compressed GeoTIFF
eb.io.write_raster(
    "outputs/result.tif",
    r.data,
    r.profile,
    nodata=-9999.0,
    descriptions=("B4", "B8", "B11"),
    compress="DEFLATE",
    overwrite=True,
)

# Cloud-Optimized GeoTIFF (COG) via write_cog or write_raster(..., cog=True)
cog_path = eb.io.write_cog(
    "outputs/result_cog.tif",
    r.data,
    r.profile,
    nodata=-9999.0,
    descriptions=("B4", "B8", "B11"),
    blocksize=512,
    overview_resampling="nearest",
)
assert eb.io.is_cog(cog_path) is True
```

!!! note "Memory-safe COG creation"
    Because GDAL's `COG` driver is CreateCopy-only, `write_cog` writes a temporary uncompressed GeoTIFF inside `tempfile.TemporaryDirectory()` and converts it on disk via `rasterio.shutil.copy(..., driver="COG")`, leaving no leftover temporary files.

---

## Multi-Raster Alignment

Use `align_to_reference` for a single raster or `align_rasters` for a batch. When a source already shares the exact `crs`, `transform`, `height`, `width`, and `nodata` of the reference, `eo-brew` copies the data directly without unnecessary re-interpolation.

```python
import eo_brew as eb

s2, scl, dem = eb.io.align_rasters(
    ["s2_10m.tif", "scl_20m.tif", "dem_30m.tif"],
    reference="s2_10m.tif",
    resampling=["bilinear", "nearest", "bilinear"],
    out_dir="aligned/",
    cog=True,
)
```

!!! tip "Choosing `resampling`: `bilinear` vs `nearest`"
    - Use **`"bilinear"`** (or `"cubic"`) for continuous physical rasters such as surface reflectance bands and elevation (DEMs).
    - Always use **`"nearest"`** (or `"mode"`) for discrete/categorical layers such as Sentinel-2 `SCL`, Landsat `QA_PIXEL`, or land-cover maps so class codes and bitmasks are never corrupted by interpolation.

---

## Spatial Clipping, Mosaicking & Stacking

- **`clip_raster`**: Crops and/or masks a raster to an AOI vector (file path, `GeoDataFrame`, or `shapely` geometry) with automatic CRS reprojection, `crop=True`/`False`, `invert=True`, and safe `float32` + `NaN` promotion for integer rasters without NoData.
- **`mosaic_rasters`**: Combines multiple tiles across differing CRSs onto a unified grid with five overlap blending strategies (`"first"`, `"last"`, `"min"`, `"max"`, `"mean"`), optional radiometric harmonization (`match_hist=True`), and GeoTIFF / COG export.
- **`stack_rasters`**: Concatenates separate single- or multi-band layers (e.g., optical bands, DEM, spectral indices) along the band axis with optional `align=True`, mixed-dtype & NoData harmonization, custom `band_names`, and COG export.

```python
import eo_brew as eb

# Seamless mosaic with histogram matching and COG output
mosaic = eb.io.mosaic_rasters(
    ["tile_west.tif", "tile_east.tif"],
    method="mean",
    match_hist=True,
    out_path="outputs/mosaic_cog.tif",
    cog=True,
)

# Subset the mosaic to an AOI polygon (auto-reprojected to raster CRS)
clipped = eb.io.clip_raster(
    mosaic,
    "study_area.gpkg",
    crop=True,
    out_path="outputs/study_area_cog.tif",
    cog=True,
)

# Stack optical composite, DEM, and custom indices into one ML feature cube
feature_stack = eb.io.stack_rasters(
    [clipped, "dem_30m.tif", "ndvi.tif"],
    align=True,
    resampling=["bilinear", "bilinear", "bilinear"],
    out_path="outputs/feature_stack_cog.tif",
    cog=True,
)
```

---

## Windowed Processing (`apply_windowed`)

Run any custom NumPy function window-by-window over single or multiple large rasters with optional halo padding (`overlap`), NoData-aware window skipping, lazy `WarpedVRT` alignment (`align=True`), and atomic Cloud-Optimized GeoTIFF export:

- **Clamped halo padding:** Uses clamped `src.read` + explicit `np.pad` (`pad_mode="reflect" | "edge" | "symmetric" | "constant"`) rather than `boundless=True`, stripping the halo cleanly before writing.
- **NoData handling:** Supports `nodata_mode="any" | "all" | "ignore"`, optional `nodata_to_nan=True`, and `skip_nodata_windows=True` (evaluated on the **core** window only).
- **Atomic COG output:** Writes to a temporary GeoTIFF inside `output_path.parent`, converts via GDAL's `COG` driver when `cog=True`, and cleans up handles/temp files on error.

```python
import numpy as np
import eo_brew as eb


def ndvi(arr: np.ndarray) -> np.ndarray:
    red, nir = arr[0], arr[1]
    return (nir - red) / (nir + red + 1e-8)


eb.io.apply_windowed(
    "s2_scene.tif",
    "outputs/ndvi_cog.tif",
    ndvi,
    window_size=512,
    nodata_to_nan=True,
    nodata=-9999.0,
    band_descriptions=["NDVI"],
    cog=True,
)
```

---

## Optional `xarray` Interoperability

When `eo-brew[xarray]` is installed (`pip install "eo-brew[xarray] @ git+https://github.com/yusri-k/eo-brew.git"`), convert seamlessly between `RasterData` and georeferenced `xarray.DataArray` objects with pixel-center `x`/`y` coordinates and `.rio` CRS/transform/NoData metadata:

```python
da = eb.io.to_xarray(r)  # -> xarray.DataArray(band, y, x)
r_back = eb.io.from_xarray(da)  # -> RasterData (accepts 2D or 3D DataArray)
```

If `xarray` or `rioxarray` is not installed, `import eo_brew` still succeeds; calling `to_xarray` or `from_xarray` raises an informative `ImportError`.

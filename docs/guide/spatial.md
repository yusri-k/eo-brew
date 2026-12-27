# Spatial Analysis & Vectorization

The `eo_brew.spatial` module groups terrain derivatives, moving-window focal statistics, polygon zonal summaries, C-speed categorical post-classification cleanup, and raster-to-vector polygonization.

## Terrain Derivatives (`compute_slope_aspect`)

Compute terrain `slope` in `[0, pi/2]` radians and downslope `aspect` in `[0, 2*pi)` radians clockwise from North directly from a single-band projected DEM:

```python
import eo_brew as eb

slope, aspect = eb.spatial.compute_slope_aspect("dem_30m.tif", z_factor=1.0)
```

---

## Focal Statistics & Local Texture (`focal_stats`)

Compute NoData-safe C-speed moving-window statistics (`"mean"`, `"std"`, `"var"`, `"min"`, `"max"`, `"range"`, `"sum"`, `"median"`) across square or circular footprints without NaN bleeding from clouds or borders:

- **Feature engineering (`append=True`):** Extract local texture layers (e.g., NIR 5×5 mean & standard deviation, or DEM local relief) and append them directly onto the input raster stack for ML modeling.
- **NoData gap-filling (`preserve_nodata=False`):** Fill small isolated NoData holes using valid neighborhood statistics while requiring at least `min_valid` valid neighbors.

```python
# 1. Append 5x5 circular NIR texture features directly onto a multispectral stack
s2_texture = eb.spatial.focal_stats(
    s2_topo,
    stats=("mean", "std", "range"),
    size=5,
    shape="circle",
    bands=["B8"],
    append=True,
    out_path="outputs/s2_texture_cog.tif",
    cog=True,
)
print(s2_texture.descriptions)
# ('B4', 'B8', 'B11', 'B8_mean_5x5', 'B8_std_5x5', 'B8_range_5x5')

# 2. Gap-fill isolated NoData holes using a 3x3 local median
dem_filled = eb.spatial.focal_stats(
    "dem_with_holes.tif",
    stats="median",
    size=3,
    min_valid=3,
    preserve_nodata=False,
)
```

---

## Zonal Statistics (`zonal_stats`)

Summarize continuous rasters (such as biomass or carbon stock) or categorical land-cover maps per polygon zone directly into a `GeoDataFrame`, reading only each polygon's bounding-box window so overlapping polygons remain accurate and large rasters stay memory-safe:

```python
# 1. Continuous zonal summary: carbon stock per forest concession polygon
agb_summary = eb.spatial.zonal_stats(
    "outputs/agb_cog.tif",
    "concessions.gpkg",
    stats=("count", "mean", "std", "p10", "p90"),
    prefix="agb_",
    out_path="outputs/concession_agb.gpkg",
)

# 2. Categorical zonal summary: land-cover area in hectares per administrative unit
lc_areas = eb.spatial.zonal_stats(
    "outputs/landcover_clean_cog.tif",
    "districts.gpkg",
    categorical=True,
    class_names={1: "forest", 2: "shrub", 3: "open"},
    prefix="lc_",
)
print(lc_areas[["lc_count", "lc_majority", "lc_class_forest_ha"]])
```

---

## Post-Classification Cleanup (`sieve_classes`, `majority_filter`)

Classified land-cover maps often contain isolated single-pixel "salt-and-pepper" noise. `eo_brew.spatial` provides two C-speed vectorized categorical cleanup filters (requiring integer class maps):

- **`sieve_classes`**: Wraps GDAL's `rasterio.features.sieve` to remove connected patches smaller than `size` pixels (4- or 8-connectivity) while leaving NoData pixels untouched.
- **`majority_filter`**: Applies a separable `size × size` modal filter via `scipy.ndimage.convolve1d` with deterministic tie-breaking that preserves the center pixel's original class on ties, plus optional NoData preservation (`preserve_nodata=True`) or gap-filling (`preserve_nodata=False`).

```python
# 1. Remove isolated patches smaller than 10 pixels (8-way connectivity)
lc_sieved = eb.spatial.sieve_classes(
    "outputs/landcover_cog.tif",
    size=10,
    connectivity=8,
)

# 2. Apply a 3x3 majority filter and export directly as a COG
lc_clean = eb.spatial.majority_filter(
    lc_sieved,
    size=3,
    preserve_nodata=True,
    out_path="outputs/landcover_clean_cog.tif",
    cog=True,
)
```

---

## Raster-to-Vector Polygonization (`polygonize_raster`)

Convert integer categorical maps (such as cleaned land-cover classifications, unsupervised clusters, binary masks, or `thematic_change` outputs) into vector polygons as a `GeoDataFrame` or directly to GeoPackage (`.gpkg`) / GeoJSON (`.geojson`):

- Filters small polygons (`min_area_ha`) **before** `dissolve=True` so isolated noise patches are removed instead of merged into `MultiPolygon` features.
- Supports optional topology-preserving simplification (`simplify_tolerance`), class subsetting (`classes`), human-readable `class_names`, and automatic `area_ha` computation for projected CRSs.

```python
# 1. Export a cleaned classification map to a GeoPackage layer
lc_gdf = eb.spatial.polygonize_raster(
    lc_clean,
    class_names={1: "forest", 2: "shrub", 3: "open"},
    min_area_ha=0.5,
    dissolve=True,
    simplify_tolerance=5.0,
    out_path="outputs/landcover.gpkg",
    layer="land_cover",
)

# 2. Export only changed pixels (band 2 == 1) from thematic_change to GeoJSON
change_gdf = eb.spatial.polygonize_raster(
    "outputs/thematic_change_cog.tif",
    band=2,
    classes=[1],
    connectivity=8,
    out_path="outputs/deforestation_patches.geojson",
)
```

# Preprocessing & Calibration

The `eo_brew.preprocess` module handles scene cleaning and radiometric/terrain calibration prior to feature engineering: cloud and shadow masking, surface reflectance scaling, illumination modeling and topographic correction, per-band normalization, and empirical CDF histogram matching—all with consistent `cog=True` export support.

## Cloud & Shadow Masking

- **`apply_mask`**: Applies any custom 2D boolean mask (`True` = discard) across all bands without mutating the input. If no NoData value is defined (or a float/NaN NoData is applied to an integer raster), the array is safely promoted to `float32`.
- **`mask_sentinel2_scl`**: Masks Sentinel-2 L2A Scene Classification Layer invalid classes `(0, 1, 3, 8, 9, 10)` by default, with optional `mask_snow=True` (class `11`) and `mask_dark=True` (class `2`).
- **`mask_landsat_qa`**: Applies bitwise filtering on integer Landsat Collection 2 L2 `QA_PIXEL` bands (bit 0 Fill, bit 1 Dilated Cloud, bit 2 Cirrus, bit 3 Cloud, bit 4 Cloud Shadow, optional bit 5 Snow).

```python
import eo_brew as eb

# Sentinel-2 L2A SCL masking
s2_clean = eb.preprocess.mask_sentinel2_scl(
    s2,
    scl,
    mask_snow=False,
    mask_dark=False,
    nodata=0,
)

# Landsat Collection 2 QA_PIXEL bitmasking
l8_clean = eb.preprocess.mask_landsat_qa(
    "l8_sr.tif",
    "l8_qa_pixel.tif",
    mask_snow=True,
    nodata=0,
)
```

---

## Surface Reflectance Scaling

`scale_reflectance` converts raw digital numbers to `float32` physical reflectance (`DN * scale + offset`) while leaving NoData pixels unscaled and unclipped:

| Sensor Preset | `scale` | `offset` | Notes |
| :--- | :--- | :--- | :--- |
| `"sentinel2"` / `"sentinel2_l2a"` | `1e-4` | `0.0` | Sentinel-2 L2A (Processing Baseline < 04.00) |
| `"sentinel2_pb04"` / `"sentinel2_l2a_pb04"` | `1e-4` | `-0.1` | Sentinel-2 L2A (Processing Baseline >= 04.00) |
| `"landsat_c2"` / `"landsat_c2_sr"` | `2.75e-5` | `-0.2` | Landsat Collection 2 Level-2 Surface Reflectance |

```python
s2_sr = eb.preprocess.scale_reflectance(
    s2_clean,
    sensor="sentinel2_pb04",
    clip=(0.0, 1.0),
    nodata=-9999.0,
)

# Or supply custom parameters without a preset
custom_sr = eb.preprocess.scale_reflectance(
    "custom_dn.tif",
    scale=0.001,
    offset=0.0,
    clip=None,
)
```

---

## Topographic Illumination Correction

Terrain slopes alter observed reflectance depending on local solar incidence angle. `eo_brew.preprocess` computes local solar illumination (`compute_illumination`) and applies vectorized per-band terrain correction (`topo_correct`). *(For standalone terrain derivatives, see `eb.spatial.compute_slope_aspect`.)*

!!! warning "Projected DEM required"
    The DEM must be single-band, use a projected CRS with linear units (e.g., UTM meters), and match the input raster's exact grid (`crs`, `transform`, `height`, `width`). Use `eb.io.align_to_reference` first if needed.

### Supported Methods

| Method | Formulation | Characteristics |
| :--- | :--- | :--- |
| `"cosine"` | `L_h = L_t * (cos_sz / cos_i)` | Pure Lambertian model; simple, can over-correct steep shadowed backslopes. |
| `"c"` | `L_h = L_t * (cos_sz + c) / (cos_i + c)` | Adds empirical diffuse-skylight term `c = a / b` from linear regression `L_t = a + b * cos_i`. |
| `"minnaert"` | `L_h = L_t * (cos_sz / cos_i) ** k` | Fits non-Lambertian roughness constant `k` via log-linear regression. |
| `"scs+c"` *(default)* | `L_h = L_t * (cos(slope) * cos_sz + c) / (cos_i + c)` | Sun-Canopy-Sensor + C correction; well-suited for forested mountainous terrain. |

Valid pixels in deep shadow (`cos_i < min_cos_i`) retain their original reflectance to avoid division-by-zero blowups. You can also pass an optional 2D boolean `mask` to restrict empirical regression fitting (`c` or `k`) to a specific land-cover stratum (such as dense forest).

```python
cos_i = eb.preprocess.compute_illumination(dem, sun_zenith=38.0, sun_azimuth=135.0)
s2_topo = eb.preprocess.topo_correct(
    s2_sr,
    dem,
    sun_zenith=38.0,
    sun_azimuth=135.0,
    method="scs+c",
    min_cos_i=0.05,
    out_path="s2_topo.tif",
    cog=True,
)
```

---

## Per-Band Normalization & Radiometric Matching

- **`normalize_raster`**: Supports per-band `"zscore"`, `"minmax"`, and `"percentile"` (e.g., 2%–98% contrast stretch with optional `clip=True`) while preserving NoData pixels and safely handling constant bands.
- **`hist_match`**: Performs exact empirical CDF matching per band to radiometrically harmonize multi-date scenes or adjacent tiles (the source and reference do not need to share the same dimensions, CRS, or transform).

```python
import eo_brew as eb

# Per-band 2-98% percentile stretch
stretched = eb.preprocess.normalize_raster(
    s2_topo,
    method="percentile",
    percentiles=(2.0, 98.0),
    clip=True,
)

# Radiometrically match t2 onto t1 before change detection
t2_matched = eb.preprocess.hist_match("s2_2025.tif", "s2_2020.tif")
```

---

## SAR Speckle Filtering (`speckle_filter`)

Apply NaN-safe Lee or Frost speckle filtering window-by-window strictly in **linear power space** (pure NumPy, delegated to `eb.io.apply_windowed`):

- When `scale="db"`, values are converted via `10 ** (x / 10)` before filtering and back via `10 * log10(max(out, eps))` afterward, preserving `NaN` positions.
- Window statistics ignore `NaN` neighbors so nodata borders and coastlines do not bleed into valid pixels, with zero seams across multi-tile windows (`overlap = size // 2`).

```python
import eo_brew as eb

eb.preprocess.speckle_filter(
    "s1_vv_db.tif",
    "outputs/s1_vv_lee_cog.tif",
    method="lee",
    size=5,
    scale="db",
    enl=4.4,
    cog=True,
    overwrite=True,
)
```

---

## Dark Object Subtraction (`dos_correct`)

Two-pass global DOS1 **additive haze subtraction only** (`out = x - (dark_value - path_radiance_offset)`):

- **Pass 1** estimates one global dark value per band across the scene (exact when `height * width <= max_sample_pixels`, evenly strided decimated read otherwise) so multi-tile outputs never show per-tile seams.
- Apply `scale_reflectance` consistently before or after `dos_correct`.

```python
import eo_brew as eb

eb.preprocess.dos_correct(
    "optical_toa.tif",
    "outputs/optical_dos_cog.tif",
    percentile=1.0,
    clip_min=0.0,
    cog=True,
    overwrite=True,
)
```

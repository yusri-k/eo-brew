# Temporal Compositing & Change Detection

The `eo_brew.temporal` module provides multi-date cloud-free compositing, continuous Change Vector Analysis (CVA), and categorical thematic change detection with transition matrices.

## Cloud-Free Temporal Compositing (`temporal_composite`)

`temporal_composite` reduces a multi-date raster time series per band (`"median"`, `"mean"`, `"min"`, `"max"`, `"std"`, or `"percentile"`) while ignoring NoData/cloud-masked pixels and keeping persistently cloudy pixels as NoData without NumPy all-NaN warnings.

```python
import eo_brew as eb

s2_comp = eb.temporal.temporal_composite(
    ["s2_jan.tif", "s2_feb.tif", "s2_mar.tif", "s2_apr.tif"],
    method="median",
    align=True,
    out_path="outputs/s2_median_cog.tif",
    cog=True,
)
```

---

## Change Vector Analysis (`change_vector_analysis`)

`change_vector_analysis` computes CVA between two dates (`t1` and `t2`) across 2 or more bands—producing Euclidean `magnitude`, change direction `angle` in `[0°, 360°)` for 2-band comparisons, and an optional binary `change_mask` when `threshold` is given (with optional `auto_align=True`).

```python
import eo_brew as eb

# Optional: radiometrically match t2 onto t1 first
t2_matched = eb.preprocess.hist_match("s2_2025.tif", "s2_2020.tif")

cva = eb.temporal.change_vector_analysis(
    "s2_2020.tif",
    t2_matched,
    bands=("B4", "B8"),
    threshold=0.25,
    auto_align=True,
    out_path="outputs/cva_2020_2025.tif",
    cog=True,
)
print(cva.descriptions)  # ('magnitude', 'angle', 'change_mask')
```

---

## Thematic Change Detection & Transition Matrices (`thematic_change`)

Compare two integer classification maps (`t1` → `t2`) to compute a vectorized `(K, K)` pixel transition matrix, automatic hectare area matrix for projected CRSs (`area_matrix_ha`), structured transition records on [`ThematicChangeResult`](../api/temporal.md), and a 2-band `int32` output raster (`("transition_code", "changed")`) with optional COG export:

```python
change = eb.temporal.thematic_change(
    "landcover_2020.tif",
    "landcover_2025.tif",
    class_names={1: "Forest", 2: "Shrub", 3: "Open"},
    auto_align=True,  # aligns t2 via nearest resampling if grids differ
    out_path="outputs/thematic_change_cog.tif",
    cog=True,
)
print(change.summary())
print(change.code_to_transition)  # e.g. {103: (1, 3), ...}
```

---

## Temporal Gap-Filling Interpolation (`interpolate_time_series`)

Gap-fill cloudy observations across a multi-date stack using `"linear"`, `"nearest"` (pure NumPy), or `"pchip"` (lazy-imported `scipy.interpolate.PchipInterpolator`; falls back to linear for 2 valid points), writing a stacked `T * B` COG (`nodata_mode="ignore"` so clouds on one date never mask other dates):

- **`max_gap`:** For interior gaps, fills only when `t_next - t_prev <= max_gap`. When `extrapolate=True`, edge dates are filled only when nearest valid distance `<= max_gap`.
- Originally valid finite observations are left untouched; 0- and 1-point series are never extrapolated.

```python
import eo_brew as eb

eb.temporal.interpolate_time_series(
    ["s2_jan.tif", "s2_feb.tif", "s2_mar.tif"],
    ["2024-01-10", "2024-02-05", "2024-03-01"],
    "outputs/s2_interp_cog.tif",
    method="linear",
    max_gap=45.0,
    extrapolate=False,
    align=True,
    cog=True,
    overwrite=True,
)
```

# Spatial-Aware Machine Learning

The `eo_brew.ml` module connects raster stacks and vector ground-truth layers to `scikit-learn` workflows with spatial cross-validation, memory-safe windowed inference, independent map validation, and windowed unsupervised clustering.

## 1. Extracting Training Samples

`extract_samples` reads feature values at `Point`/`MultiPoint` (via vectorized `rasterio.transform.rowcol`) and `Polygon`/`MultiPolygon` (via `rasterio.features.rasterize`) geometries.

- Automatically reprojects the vector layer when its CRS differs from `raster.crs`.
- Drops pixels containing `nodata` or non-finite values when `drop_nodata=True`.
- Supports per-polygon pixel-space erosion (`erode_pixels`, `keep_small`) to drop mixed edge pixels, `max_samples_per_geometry`, and reproducible stratified sampling (`sampling="equal"|"proportional"`, `n_samples`, `max_per_class`).

```python
import eo_brew as eb

samples = eb.ml.extract_samples(
    "s2_ready.tif",
    "carbon_plots.gpkg",
    target_col="land_cover",
    drop_nodata=True,
    erode_pixels=1,
    keep_small=True,
    sampling="equal",
    max_per_class=200,
    random_state=42,
)
print(samples.n_samples, samples.n_features, samples.feature_names)
```

---

## 2. Why Spatial Block Cross-Validation?

Remote sensing pixels exhibit strong spatial autocorrelation: neighboring pixels from the same forest stand or training polygon have nearly identical spectra. Standard random K-fold splits scatter adjacent pixels across both train and validation folds, causing **spatial data leakage** and overly optimistic accuracy estimates.

`spatial_block_cv` partitions sample coordinates into discrete square spatial blocks (`spatial_block_groups`) so all pixels within a block stay strictly in either the training fold or the validation fold:

- For **classification**, uses `StratifiedGroupKFold` when every class spans at least `n_splits` spatial blocks (falling back safely to `GroupKFold` otherwise).
- For **regression**, uses `GroupKFold`.

---

## 3. Training Models (`fit_from_vector`)

`fit_from_vector` combines sample extraction, cross-validation, metric computation (`compute_metrics`), and final fitting into a single call returning a [`RasterModel`](../api/ml.md).

- Supports any `scikit-learn` estimator or `Pipeline` (cloned internally so your estimator object is never mutated).
- Defaults to `RandomForestClassifier` or `RandomForestRegressor` when `estimator=None`, auto-detecting `"classification"` vs `"regression"` from `estimator` or target dtype (`task="auto"`).
- Automatically encodes string classification labels (e.g., `"forest"`, `"shrub"`, `"open"`) into contiguous integer raster codes while keeping `model.class_to_code` and `model.code_to_class`.

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pipe = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("rf", RandomForestRegressor(n_estimators=100, random_state=42)),
    ]
)

model = eb.ml.fit_from_vector(
    "s2_ready.tif",
    "carbon_plots.gpkg",
    target_col="agb_ton_ha",
    estimator=pipe,
    cv="spatial_block",
    n_splits=5,
    block_size=240.0,
    random_state=42,
)

print(model.cv_summary)
# {'r2': ..., 'r2_mean': ..., 'r2_std': ..., 'rmse': ..., 'mae': ...}
```

!!! tip "Full `scikit-learn` interoperability"
    `RasterModel` wraps the underlying fitted `scikit-learn` object directly on `model.estimator`, so you can immediately serialize models with `joblib.dump(model, "model.joblib")`, inspect `feature_importances_`, or pass tuned `GridSearchCV` / `Pipeline` estimators straight into `fit_from_vector`.

---

## 4. Memory-Safe Windowed Prediction (`predict_to_raster`)

When passed a raster file path, `predict_to_raster` streams the input window-by-window (`block_size × block_size`) via `rasterio.open` without loading the entire scene into RAM, skips all-NoData windows, and optionally writes:

- **`proba_path`** (classification only): multi-band class probabilities (`proba_dtype="float32"` or compact `"uint8"` integer percent `0–100` with default `nodata=255`).
- **`uncertainty_path`**: single-band `float32` uncertainty raster (**higher = more uncertain**):
  - **Classification:** computed from unquantized `float32` probabilities via `uncertainty_method="margin"` (`1 - (p1 - p2)`, default), `"least_confidence"` (`1 - max(p)`), or `"entropy"` (normalized Shannon entropy).
  - **Regression:** standard deviation across base estimators for ensembles exposing `estimators_` (such as `RandomForestRegressor`, `ExtraTreesRegressor`, or `BaggingRegressor`, including when wrapped in a `sklearn.pipeline.Pipeline`).
- **`cog=True`**: converts all written outputs on disk to Cloud-Optimized GeoTIFFs via GDAL's `COG` driver.

```python
eb.ml.predict_to_raster(
    model,
    "s2_ready.tif",
    "outputs/agb_cog.tif",
    block_size=512,
    uncertainty_path="outputs/agb_uncertainty_cog.tif",
    cog=True,
)
assert eb.io.is_cog("outputs/agb_cog.tif")
```

---

## 5. Independent Map Validation & Olofsson (2014) Area Estimates (`validate_map`)

Validate any finished classification or continuous prediction raster against an independent reference point or polygon dataset (with automatic CRS reprojection and NoData filtering):

- **Classification maps:** Returns a remote-sensing [`ConfusionMatrix`](../api/ml.md) (**rows = map / predicted**, **columns = reference / true**) with UA/PA/CE/OE/OA/Kappa/F1 plus optional Markdown, CSV, dict, DataFrame (lazy `pandas`), and plotting (`plot_confusion_matrix`, lazy `matplotlib`). When `area_adjusted=True` (default), also computes **Olofsson et al. (2014)** unbiased area-adjusted accuracies, reference area estimates (pixels & hectares), and 95% confidence intervals using full mapped raster pixel counts as stratum weights *(assumes a probability sample)*.
- **Regression maps:** Computes `r2`, `rmse`, `mae`, `bias` (mean error), and `rrmse` (relative RMSE %).

```python
val = eb.ml.validate_map(
    "outputs/landcover_cog.tif",
    "validation_plots.gpkg",
    target_col="land_cover",
    code_to_class=lc_model.code_to_class,
    area_adjusted=True,
    z_score=1.96,
)
print(val.summary())
print(val.confusion_matrix.to_markdown())
fig, ax = eb.ml.plot_confusion_matrix(val.confusion_matrix, normalize="row")
```

---

## 6. Unsupervised Clustering (`unsupervised_cluster`)

Cluster large multi-band rasters without labeled ground truth using `KMeans` or `MiniBatchKMeans`. A lightweight two-pass windowed sampling strategy draws up to `n_samples` spatially proportional valid pixels, optionally standardizes features (`standardize=True`), and predicts cluster IDs block-by-block—either in memory (`out_path=None`) or streamed directly to GeoTIFF / COG on disk.

```python
clusters = eb.ml.unsupervised_cluster(
    "s2_ready.tif",
    n_clusters=6,
    algorithm="minibatch_kmeans",
    standardize=True,
    n_samples=20_000,
    block_size=512,
    out_path="outputs/clusters_cog.tif",
    cog=True,
)
print(clusters.cluster_counts, clusters.inertia)
```

!!! tip "Post-classification cleanup & vector export"
    Clean isolated noise patches on integer land-cover or cluster maps with `eb.spatial.sieve_classes` and `eb.spatial.majority_filter`, then export directly to GeoPackage/GeoJSON with `eb.spatial.polygonize_raster`—see the [Spatial Analysis Guide](spatial.md).

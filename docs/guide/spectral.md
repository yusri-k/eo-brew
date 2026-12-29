# Spectral Math & PCA

The `eo_brew.spectral` module provides sensor-agnostic band algebra, normalized difference indices, and memory-safe windowed Principal Component Analysis (PCA).

## Universal Band Math (`band_math`, `normalized_difference`)

Rather than locking users into a rigid list of hard-coded spectral indices, `eo_brew.spectral` provides universal vectorized band algebra via `band_math` and `normalized_difference`.

- **Safe AST evaluation (no `eval()`):** String expressions are parsed with `ast.parse(..., mode="eval")` and evaluated against a strict whitelist of numeric operators, comparisons, and NumPy math functions (`abs`, `sqrt`, `log`, `log10`, `log1p`, `exp`, `power`, `clip`, `minimum`, `maximum`, `where`, trigonometric functions, `floor`, `ceil`, `round`).
- **Automatic band namespace:** Bands are accessible by positional aliases (`b1`, `b2`, ...), valid identifier `raster.descriptions` (e.g., `B4`, `B8`, `HH`, `HV`), or custom `bands={alias: index_or_name}` mappings.
- **NoData & zero-division safety:** Division by zero, negative logarithms/roots, and NoData pixels inside `where(...)` cleanly propagate to `nodata` without spurious warnings.

```python
import eo_brew as eb

# 1. Optical feature engineering with expression chaining + append=True
s2_features = eb.spectral.band_math(
    s2_topo,
    {
        "ndvi": "(B8 - B4) / (B8 + B4)",
        "nbr": "(B8 - B11) / (B8 + B11)",
        "veg_mask": "where((ndvi > 0.3) & (B8 > 0.2), ndvi, 0.0)",
    },
    append=True,
    clip=(-1.0, 1.0),
)

# 2. Works seamlessly for SAR dual-pol rasters (HH, HV)
sar_features = eb.spectral.band_math(
    "alos_palsar.tif",
    {
        "rvi": "4 * HV / (HH + HV)",
        "ratio_db": "10 * log10(HV / HH)",
    },
)

# 3. Quick normalized difference helper: (A - B) / (A + B)
nd = eb.spectral.normalized_difference(
    s2_topo, "B8", "B4", name="NDVI", clip=(-1.0, 1.0)
)
```

---

## Windowed Principal Component Analysis (`raster_pca`)

`raster_pca` performs two-pass proportional windowed sampling (`n_samples`, `block_size`), optional `StandardScaler` standardization (`standardize=True`), and block-wise transformation to `float32` bands (`PC1`, `PC2`, ...)—supporting fixed component counts, variance-ratio thresholds (e.g., `n_components=0.95`), and direct GeoTIFF / COG export (`cog=True`). Returns a [`PCAResult`](../api/spectral.md) with `summary()`, `to_markdown()`, `loadings`, `loadings_to_dict()`, `loadings_dataframe()`, `explained_variance_percent`, `cumulative_variance_percent`, and `band_names`.

```python
import eo_brew as eb

pca_res = eb.spectral.raster_pca(
    "s2_ready.tif",
    n_components=0.95,
    standardize=True,
    n_samples=20_000,
    block_size=512,
    out_path="outputs/s2_pca_cog.tif",
    cog=True,
)
print(pca_res.summary())
print(pca_res.to_markdown(top_n=3))
```

---

## Embedding & Spectral Similarity (`raster_similarity`)

`raster_similarity` streams a multi-band raster window-by-window via `eo_brew.io.apply_windowed` and computes per-pixel similarity or distance against one or more finite reference vectors—ideal for high-band GeoFM embeddings (64–128 bands) or hyperspectral signatures.

- **`"cosine"`** (`[-1, 1]`, **higher = more similar**)
- **`"cosine_distance"`** (`1 - cosine`, `[0, 2]`, **lower = more similar**)
- **`"euclidean"`** (`[0, +inf)`, **lower = more similar**)

```python
import numpy as np
import eo_brew as eb

# Single 64-band reference embedding -> 1-band similarity COG
target_vec = np.ones(64, dtype=np.float32)
eb.spectral.raster_similarity(
    "geofm_embeddings.tif",
    target_vec,
    "outputs/similarity_cog.tif",
    metric="cosine",
    cog=True,
    overwrite=True,
)
```

---

## Linear Spectral Unmixing (`spectral_unmix`)

Estimate per-pixel endmember abundances via non-negative least squares (`scipy.optimize.nnls`, lazy-imported), with optional FCLS sum-to-one augmentation and unaugmented reconstruction RMSE band:

```python
import numpy as np
import eo_brew as eb

endmembers = np.array(
    [
        [0.05, 0.45, 0.25],  # vegetation
        [0.25, 0.28, 0.35],  # bare soil
        [0.02, 0.01, 0.00],  # water
    ],
    dtype=np.float32,
)
eb.spectral.spectral_unmix(
    "s2_sr.tif",
    endmembers,
    "outputs/unmix_cog.tif",
    endmember_names=("veg", "soil", "water"),
    sum_to_one=True,
    include_rmse=True,
    cog=True,
    overwrite=True,
)
```

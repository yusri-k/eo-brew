"""Vector-to-raster sample extraction for spatial machine learning workflows."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

import geopandas as gpd
import numpy as np
import rasterio.features
import rasterio.transform
from rasterio.crs import CRS
from scipy.ndimage import binary_erosion

from eo_brew.io import RasterData, read_raster

RasterInput: TypeAlias = str | Path | RasterData
VectorInput: TypeAlias = str | Path | gpd.GeoDataFrame
SamplingStrategy: TypeAlias = Literal["all", "equal", "proportional"]

_POINT_TYPES = frozenset({"Point", "MultiPoint"})
_POLYGON_TYPES = frozenset({"Polygon", "MultiPolygon"})
_VALID_SAMPLING = frozenset({"all", "equal", "proportional"})


@dataclass
class SampleData:
    """Extracted tabular training/evaluation samples paired with spatial coordinates.

    Parameters
    ----------
    X : np.ndarray
        2D feature matrix of shape ``(n_samples, n_features)`` with floating dtype.
    y : np.ndarray
        1D target array of shape ``(n_samples,)``.
    coords : np.ndarray
        2D array of shape ``(n_samples, 2)`` containing pixel-center ``(x, y)``
        coordinates in ``crs``.
    feature_names : tuple[str, ...]
        Feature names aligned with columns of ``X``.
    crs : rasterio.crs.CRS | None
        Coordinate reference system of ``coords``.
    geometry_ids : np.ndarray | None, optional
        1D integer array mapping each sample to its originating vector feature
        row index, by default ``None``.
    """

    X: np.ndarray
    y: np.ndarray
    coords: np.ndarray
    feature_names: tuple[str, ...]
    crs: CRS | None
    geometry_ids: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.X.ndim != 2:
            msg = f"X must be 2D (n_samples, n_features), got {self.X.ndim}D."
            raise ValueError(msg)
        if self.y.ndim != 1 or self.y.shape[0] != self.X.shape[0]:
            msg = (
                f"y must be 1D with length {self.X.shape[0]}, got shape {self.y.shape}."
            )
            raise ValueError(msg)
        if self.coords.ndim != 2 or self.coords.shape != (self.X.shape[0], 2):
            msg = (
                f"coords must have shape ({self.X.shape[0]}, 2), "
                f"got {self.coords.shape}."
            )
            raise ValueError(msg)
        if len(self.feature_names) != self.X.shape[1]:
            msg = (
                f"feature_names length ({len(self.feature_names)}) must match "
                f"n_features ({self.X.shape[1]})."
            )
            raise ValueError(msg)
        if self.geometry_ids is not None and (
            self.geometry_ids.ndim != 1 or self.geometry_ids.shape[0] != self.X.shape[0]
        ):
            msg = (
                f"geometry_ids must be 1D with length {self.X.shape[0]}, "
                f"got shape {self.geometry_ids.shape}."
            )
            raise ValueError(msg)

    @property
    def n_samples(self) -> int:
        """Number of extracted samples."""
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        """Number of raster feature bands."""
        return int(self.X.shape[1])


def _load_raster(raster: RasterInput) -> RasterData:
    """Load a raster from path or return an existing :class:`RasterData`."""
    if isinstance(raster, RasterData):
        return raster
    if isinstance(raster, (str, Path)):
        return read_raster(raster)
    msg = f"Expected str, Path, or RasterData, got {type(raster).__name__}."
    raise TypeError(msg)


def _load_vector(vector: VectorInput) -> gpd.GeoDataFrame:
    """Load a vector file or return a shallow copy of a ``GeoDataFrame``."""
    if isinstance(vector, gpd.GeoDataFrame):
        return vector.copy()
    if isinstance(vector, (str, Path)):
        return gpd.read_file(vector)
    msg = f"Expected str, Path, or GeoDataFrame, got {type(vector).__name__}."
    raise TypeError(msg)


def _resolve_feature_names(raster: RasterData) -> tuple[str, ...]:
    """Derive feature names from band descriptions or fallback to ``band_1..N``."""
    if len(raster.descriptions) == raster.count and all(
        isinstance(desc, str) and len(desc.strip()) > 0 for desc in raster.descriptions
    ):
        return tuple(str(desc) for desc in raster.descriptions)
    return tuple(f"band_{idx}" for idx in range(1, raster.count + 1))


def _allocate_proportional_quotas(
    counts: np.ndarray,
    target_total: int,
) -> np.ndarray:
    """Allocate proportional per-class sample quotas using largest remainder."""
    total = int(counts.sum())
    if target_total >= total:
        return counts.copy()
    exact = counts * (float(target_total) / float(total))
    quotas = np.minimum(np.floor(exact).astype(np.int64), counts)
    remainder = int(target_total - int(quotas.sum()))
    if remainder > 0:
        frac = exact - quotas
        eligible = np.flatnonzero(quotas < counts)
        order = eligible[np.argsort(-frac[eligible], kind="mergesort")]
        quotas[order[:remainder]] += 1
    return quotas


def _apply_stratified_sampling(
    y_all: np.ndarray,
    *,
    sampling: SamplingStrategy,
    n_samples: int | None,
    max_per_class: int | None,
    random_state: int | None,
) -> np.ndarray:
    """Return sorted sample indices selected according to stratified strategy."""
    rng = np.random.default_rng(random_state)
    classes = np.unique(y_all)
    class_indices = [np.flatnonzero(y_all == cls) for cls in classes]
    avail_counts = np.array([idxs.size for idxs in class_indices], dtype=np.int64)
    n_classes = len(classes)

    if sampling == "equal":
        if n_samples is not None:
            per_class = max(1, n_samples // n_classes)
        elif max_per_class is not None:
            per_class = max_per_class
        else:
            per_class = int(np.min(avail_counts))
        if max_per_class is not None:
            per_class = min(per_class, max_per_class)
        quotas = np.full(n_classes, per_class, dtype=np.int64)
        warn_shortage = True
    elif sampling == "proportional":
        if n_samples is not None:
            target = min(n_samples, int(avail_counts.sum()))
            quotas = _allocate_proportional_quotas(avail_counts, target)
            if max_per_class is not None:
                quotas = np.minimum(quotas, max_per_class)
        elif max_per_class is not None:
            quotas = np.minimum(avail_counts, max_per_class)
        else:
            msg = (
                "n_samples or max_per_class must be provided when "
                "sampling='proportional'."
            )
            raise ValueError(msg)
        warn_shortage = True
    else:
        assert max_per_class is not None
        quotas = np.minimum(avail_counts, max_per_class)
        warn_shortage = False

    selected: list[np.ndarray] = []
    for cls, idxs, quota in zip(classes, class_indices, quotas, strict=True):
        q = int(quota)
        if q < 0:
            continue
        if idxs.size < q:
            if warn_shortage:
                warnings.warn(
                    f"Class {cls!r} has only {idxs.size} available sample(s), "
                    f"fewer than requested {q}; taking all available pixels.",
                    UserWarning,
                    stacklevel=3,
                )
            selected.append(idxs)
        elif idxs.size > q:
            chosen = np.sort(rng.choice(idxs, size=q, replace=False))
            selected.append(chosen)
        else:
            selected.append(idxs)

    if not selected:
        msg = "Stratified sampling produced zero samples."
        raise ValueError(msg)
    return np.sort(np.concatenate(selected))


def _rasterize_eroded_polygon(
    geom: object,
    *,
    height: int,
    width: int,
    transform: rasterio.Affine,
    all_touched: bool,
    erode_pixels: int,
    keep_small: bool,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Rasterize a single polygon and erode it in raster pixel space.

    Returns ``(rows, cols, dropped_due_to_erosion)``.
    """
    mask = rasterio.features.rasterize(
        [(geom, 1)],
        out_shape=(height, width),
        transform=transform,
        fill=0,
        all_touched=all_touched,
        dtype="uint8",
    ).astype(bool)

    if not np.any(mask):
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            False,
        )

    eroded = binary_erosion(mask, iterations=erode_pixels, border_value=0)
    if np.any(eroded):
        r, c = np.nonzero(eroded)
        return r.astype(np.int64), c.astype(np.int64), False

    if keep_small:
        r, c = np.nonzero(mask)
        return r.astype(np.int64), c.astype(np.int64), False

    return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), True


def extract_samples(
    raster: RasterInput,
    vector: VectorInput,
    target_col: str,
    *,
    drop_nodata: bool = True,
    all_touched: bool = False,
    max_samples_per_geometry: int | None = None,
    erode_pixels: int = 0,
    keep_small: bool = True,
    sampling: SamplingStrategy = "all",
    n_samples: int | None = None,
    max_per_class: int | None = None,
    random_state: int | None = None,
) -> SampleData:
    """Extract raster band features and spatial coordinates at vector geometries.

    Supports ``Point``, ``MultiPoint``, ``Polygon``, and ``MultiPolygon``
    geometries (including mixed collections). Automatically reprojects the
    vector layer to ``raster.crs`` when both CRSs are defined and differ.

    Parameters
    ----------
    raster : str | Path | RasterData
        Multi-band feature raster.
    vector : str | Path | geopandas.GeoDataFrame
        Vector layer containing training/evaluation geometries and ``target_col``.
    target_col : str
        Column name in ``vector`` holding target labels or continuous values.
    drop_nodata : bool, optional
        If ``True``, drops samples containing ``raster.nodata`` or non-finite
        values in any band, by default ``True``.
    all_touched : bool, optional
        Passed to ``rasterio.features.rasterize`` for polygon geometries, by
        default ``False``.
    max_samples_per_geometry : int | None, optional
        Optional cap on valid samples retained per vector feature geometry using
        deterministic random subsampling, by default ``None``.
    erode_pixels : int, optional
        Non-negative number of binary erosion iterations applied to each
        ``Polygon``/``MultiPolygon`` **individually in raster pixel space** to
        remove mixed edge pixels (works for non-square pixels, rotated
        transforms, geographic CRS, and shared borders). Ignored (with warning)
        for ``Point``/``MultiPoint`` geometries. Default ``0``.
    keep_small : bool, optional
        When ``erode_pixels > 0`` removes all pixels of a polygon, ``True``
        falls back to the original uneroded mask; ``False`` drops the polygon
        and emits a warning with the dropped count. Default ``True``.
    sampling : {"all", "equal", "proportional"}, optional
        Stratified per-class sampling strategy applied without replacement
        after NoData filtering and ``max_samples_per_geometry``. Default
        ``"all"``.
    n_samples : int | None, optional
        Optional total target sample count used with ``sampling="equal"`` or
        ``sampling="proportional"``.
    max_per_class : int | None, optional
        Optional maximum samples retained per class.
    random_state : int | None, optional
        Random seed used for reproducible subsampling and stratified sampling,
        by default ``None``.

    Returns
    -------
    SampleData
        Extracted features ``X``, target values ``y``, pixel-center ``coords``,
        ``feature_names``, ``crs``, and ``geometry_ids``.
    """
    if max_samples_per_geometry is not None and (
        isinstance(max_samples_per_geometry, bool) or max_samples_per_geometry <= 0
    ):
        msg = (
            "max_samples_per_geometry must be a positive integer, "
            f"got {max_samples_per_geometry!r}."
        )
        raise ValueError(msg)

    if (
        isinstance(erode_pixels, bool)
        or not isinstance(erode_pixels, int)
        or erode_pixels < 0
    ):
        msg = f"erode_pixels must be a non-negative integer, got {erode_pixels!r}."
        raise ValueError(msg)

    if sampling not in _VALID_SAMPLING:
        valid_s = ", ".join(sorted(_VALID_SAMPLING))
        msg = f"Unknown sampling strategy {sampling!r}. Valid options: {valid_s}."
        raise ValueError(msg)

    if n_samples is not None and (
        isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples <= 0
    ):
        msg = f"n_samples must be a positive integer or None, got {n_samples!r}."
        raise ValueError(msg)

    if max_per_class is not None and (
        isinstance(max_per_class, bool)
        or not isinstance(max_per_class, int)
        or max_per_class <= 0
    ):
        msg = (
            f"max_per_class must be a positive integer or None, got {max_per_class!r}."
        )
        raise ValueError(msg)

    src_raster = _load_raster(raster)
    gdf = _load_vector(vector)

    if len(gdf) == 0:
        msg = "vector layer is empty; at least one feature is required."
        raise ValueError(msg)
    if target_col not in gdf.columns:
        msg = (
            f"target_col {target_col!r} not found in vector columns: "
            f"{list(gdf.columns)!r}."
        )
        raise ValueError(msg)

    orig_row_ids = np.arange(len(gdf), dtype=np.int64)
    geom_valid = gdf.geometry.notna() & ~gdf.geometry.is_empty
    target_valid = gdf[target_col].notna()
    keep_mask = (geom_valid & target_valid).to_numpy(dtype=bool)

    if not np.any(keep_mask):
        msg = "No valid vector features with non-empty geometry and non-null target."
        raise ValueError(msg)

    gdf = gdf.loc[keep_mask].copy()
    kept_ids = orig_row_ids[keep_mask]

    if gdf.crs is not None and src_raster.crs is not None and gdf.crs != src_raster.crs:
        gdf = gdf.to_crs(src_raster.crs)

    geometries = gdf.geometry.tolist()
    targets_raw = gdf[target_col].to_numpy()

    point_xs: list[float] = []
    point_ys: list[float] = []
    point_geom_ids: list[int] = []
    point_targets: list[object] = []

    poly_shapes: list[tuple[object, int]] = []
    poly_geom_ids: list[int] = []
    poly_targets: list[object] = []

    for geom, row_id, target_val in zip(geometries, kept_ids, targets_raw, strict=True):
        gtype = geom.geom_type
        if gtype in _POINT_TYPES:
            sub_points = [geom] if gtype == "Point" else list(geom.geoms)
            for pt in sub_points:
                if not pt.is_empty:
                    point_xs.append(float(pt.x))
                    point_ys.append(float(pt.y))
                    point_geom_ids.append(int(row_id))
                    point_targets.append(target_val)
        elif gtype in _POLYGON_TYPES:
            slot = len(poly_shapes) + 1
            poly_shapes.append((geom, slot))
            poly_geom_ids.append(int(row_id))
            poly_targets.append(target_val)
        else:
            msg = (
                f"Unsupported geometry type {gtype!r}. Only Point, MultiPoint, "
                "Polygon, and MultiPolygon geometries are supported."
            )
            raise ValueError(msg)

    if erode_pixels > 0 and point_xs:
        warnings.warn(
            "erode_pixels > 0 applies only to Polygon/MultiPolygon geometries "
            "and is ignored for Point/MultiPoint geometries.",
            UserWarning,
            stacklevel=2,
        )

    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    gid_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []

    height, width = src_raster.height, src_raster.width

    if point_xs:
        raw_rows, raw_cols = rasterio.transform.rowcol(
            src_raster.transform,
            point_xs,
            point_ys,
        )
        pt_rows = np.asarray(raw_rows, dtype=np.int64)
        pt_cols = np.asarray(raw_cols, dtype=np.int64)
        in_bounds = (
            (pt_rows >= 0) & (pt_rows < height) & (pt_cols >= 0) & (pt_cols < width)
        )
        if np.any(in_bounds):
            row_parts.append(pt_rows[in_bounds])
            col_parts.append(pt_cols[in_bounds])
            gid_parts.append(np.asarray(point_geom_ids, dtype=np.int64)[in_bounds])
            target_parts.append(
                np.asarray(point_targets, dtype=targets_raw.dtype)[in_bounds]
            )

    if poly_shapes:
        if erode_pixels == 0:
            burned = rasterio.features.rasterize(
                poly_shapes,
                out_shape=(height, width),
                transform=src_raster.transform,
                fill=0,
                all_touched=all_touched,
                dtype="int32",
            )
            p_rows, p_cols = np.nonzero(burned > 0)
            if p_rows.size > 0:
                slots = burned[p_rows, p_cols] - 1
                row_parts.append(p_rows.astype(np.int64))
                col_parts.append(p_cols.astype(np.int64))
                gid_parts.append(np.asarray(poly_geom_ids, dtype=np.int64)[slots])
                target_parts.append(
                    np.asarray(poly_targets, dtype=targets_raw.dtype)[slots]
                )
        else:
            dropped_small = 0
            for (geom, _), gid_val, t_val in zip(
                poly_shapes, poly_geom_ids, poly_targets, strict=True
            ):
                p_rows, p_cols, was_dropped = _rasterize_eroded_polygon(
                    geom,
                    height=height,
                    width=width,
                    transform=src_raster.transform,
                    all_touched=all_touched,
                    erode_pixels=erode_pixels,
                    keep_small=keep_small,
                )
                if was_dropped:
                    dropped_small += 1
                    continue
                if p_rows.size > 0:
                    row_parts.append(p_rows)
                    col_parts.append(p_cols)
                    gid_parts.append(np.full(p_rows.size, gid_val, dtype=np.int64))
                    target_parts.append(
                        np.full(p_rows.size, t_val, dtype=targets_raw.dtype)
                    )
            if dropped_small > 0:
                warnings.warn(
                    f"Dropped {dropped_small} polygon(s) whose area vanished "
                    f"after erode_pixels={erode_pixels} (keep_small=False).",
                    UserWarning,
                    stacklevel=2,
                )

    if not row_parts:
        msg = "No raster pixels intersected the provided vector geometries."
        raise ValueError(msg)

    rows = np.concatenate(row_parts)
    cols = np.concatenate(col_parts)
    geom_ids = np.concatenate(gid_parts)
    y_all = np.concatenate(target_parts)

    if isinstance(src_raster.data, np.ma.MaskedArray):
        raw_data = np.asarray(src_raster.data.data)
        pixel_masked = np.any(
            np.ma.getmaskarray(src_raster.data)[:, rows, cols],
            axis=0,
        )
    else:
        raw_data = np.asarray(src_raster.data)
        pixel_masked = np.zeros(rows.shape[0], dtype=bool)

    extracted = raw_data[:, rows, cols].T
    out_float_dtype = np.float64 if extracted.dtype == np.float64 else np.float32
    x_all = extracted.astype(out_float_dtype, copy=False)

    if drop_nodata:
        valid = np.all(np.isfinite(x_all), axis=1) & ~pixel_masked
        if src_raster.nodata is not None and not (
            isinstance(src_raster.nodata, (float, np.floating))
            and math.isnan(float(src_raster.nodata))
        ):
            valid &= ~np.any(extracted == src_raster.nodata, axis=1)

        rows = rows[valid]
        cols = cols[valid]
        geom_ids = geom_ids[valid]
        y_all = y_all[valid]
        x_all = x_all[valid]

    if rows.size == 0:
        msg = "No valid samples remained after filtering nodata/non-finite pixels."
        raise ValueError(msg)

    if max_samples_per_geometry is not None:
        rng = np.random.default_rng(random_state)
        selected_indices: list[np.ndarray] = []
        for gid in np.unique(geom_ids):
            idxs = np.flatnonzero(geom_ids == gid)
            if idxs.size > max_samples_per_geometry:
                chosen = np.sort(
                    rng.choice(idxs, size=max_samples_per_geometry, replace=False)
                )
                selected_indices.append(chosen)
            else:
                selected_indices.append(idxs)
        keep_idx = np.concatenate(selected_indices)
        rows = rows[keep_idx]
        cols = cols[keep_idx]
        geom_ids = geom_ids[keep_idx]
        y_all = y_all[keep_idx]
        x_all = x_all[keep_idx]

    if sampling != "all" or max_per_class is not None:
        keep_idx = _apply_stratified_sampling(
            y_all,
            sampling=sampling,
            n_samples=n_samples,
            max_per_class=max_per_class,
            random_state=random_state,
        )
        rows = rows[keep_idx]
        cols = cols[keep_idx]
        geom_ids = geom_ids[keep_idx]
        y_all = y_all[keep_idx]
        x_all = x_all[keep_idx]

    xs_center, ys_center = rasterio.transform.xy(
        src_raster.transform,
        rows,
        cols,
        offset="center",
    )
    coords = np.column_stack(
        [
            np.asarray(xs_center, dtype=np.float64),
            np.asarray(ys_center, dtype=np.float64),
        ]
    )

    return SampleData(
        X=np.ascontiguousarray(x_all),
        y=np.asarray(y_all),
        coords=coords,
        feature_names=_resolve_feature_names(src_raster),
        crs=src_raster.crs,
        geometry_ids=geom_ids,
    )

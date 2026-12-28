"""Unit tests for polygon erosion, stratified sampling, uint8 proba, & uncertainty."""

from __future__ import annotations

import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from shapely.geometry import Point, box

from eo_brew.io import RasterData, is_cog, read_raster, write_raster
from eo_brew.ml import RasterModel, extract_samples, predict_to_raster
from eo_brew.ml.predict import _compute_classification_uncertainty


def _make_raster(
    data: np.ndarray,
    *,
    res: float = 10.0,
    nodata: int | float | None = -9999.0,
) -> RasterData:
    crs = CRS.from_epsg(32749)
    transform = from_origin(400_000.0, 9_200_000.0, res, res)
    profile = {
        "driver": "GTiff",
        "dtype": str(data.dtype),
        "nodata": nodata,
        "width": int(data.shape[2]),
        "height": int(data.shape[1]),
        "count": int(data.shape[0]),
        "crs": crs,
        "transform": transform,
    }
    return RasterData(
        data=data,
        profile=profile,
        crs=crs,
        transform=transform,
        nodata=nodata,
        descriptions=tuple(f"b{i + 1}" for i in range(data.shape[0])),
    )


def test_extract_samples_erosion_and_keep_small() -> None:
    arr = np.ones((2, 20, 20), dtype=np.float32)
    r = _make_raster(arr)
    x0, y0 = 400_000.0, 9_200_000.0

    # Large 6x6 polygon and tiny 2x2 polygon
    big = box(x0 + 20.0, y0 - 80.0, x0 + 80.0, y0 - 20.0)
    tiny = box(x0 + 120.0, y0 - 140.0, x0 + 140.0, y0 - 120.0)
    gdf = gpd.GeoDataFrame(
        {"cls": ["forest", "water"]},
        geometry=[big, tiny],
        crs=r.crs,
    )

    s0 = extract_samples(r, gdf, "cls", erode_pixels=0)
    assert int(np.sum(s0.y == "forest")) == 36
    assert int(np.sum(s0.y == "water")) == 4

    # 1-px erosion: 6x6 -> 4x4 (16 px); 2x2 vanishes -> keep_small=True falls back
    s_keep = extract_samples(r, gdf, "cls", erode_pixels=1, keep_small=True)
    assert int(np.sum(s_keep.y == "forest")) == 16
    assert int(np.sum(s_keep.y == "water")) == 4

    # keep_small=False drops the tiny polygon with a warning
    with pytest.warns(UserWarning, match="Dropped 1 polygon"):
        s_drop = extract_samples(r, gdf, "cls", erode_pixels=1, keep_small=False)
    assert int(np.sum(s_drop.y == "forest")) == 16
    assert int(np.sum(s_drop.y == "water")) == 0

    # Negative erode_pixels rejected
    with pytest.raises(ValueError, match="non-negative integer"):
        extract_samples(r, gdf, "cls", erode_pixels=-1)


def test_extract_samples_point_erosion_warns_and_is_unaffected() -> None:
    arr = np.ones((2, 10, 10), dtype=np.float32)
    r = _make_raster(arr)
    x0, y0 = 400_000.0, 9_200_000.0
    gdf = gpd.GeoDataFrame(
        {"cls": ["a", "b"]},
        geometry=[Point(x0 + 15.0, y0 - 15.0), Point(x0 + 55.0, y0 - 55.0)],
        crs=r.crs,
    )
    with pytest.warns(UserWarning, match="ignored for Point"):
        s = extract_samples(r, gdf, "cls", erode_pixels=2)
    assert s.n_samples == 2


def test_extract_samples_stratified_reproducible_and_shortage() -> None:
    arr = np.arange(2 * 20 * 20, dtype=np.float32).reshape(2, 20, 20)
    r = _make_raster(arr)
    x0, y0 = 400_000.0, 9_200_000.0

    # Class "a": 36 px, class "b": 4 px
    big = box(x0 + 10.0, y0 - 70.0, x0 + 70.0, y0 - 10.0)
    small = box(x0 + 120.0, y0 - 140.0, x0 + 140.0, y0 - 120.0)
    gdf = gpd.GeoDataFrame(
        {"cls": ["a", "b"]},
        geometry=[big, small],
        crs=r.crs,
    )

    # Equal with shortage warning (request 20 total -> 10 per class; "b" only has 4)
    with pytest.warns(UserWarning, match="fewer than requested"):
        s1 = extract_samples(
            r, gdf, "cls", sampling="equal", n_samples=20, random_state=7
        )
    with pytest.warns(UserWarning, match="fewer than requested"):
        s2 = extract_samples(
            r, gdf, "cls", sampling="equal", n_samples=20, random_state=7
        )

    assert int(np.sum(s1.y == "a")) == 10
    assert int(np.sum(s1.y == "b")) == 4
    assert s1.geometry_ids is not None
    assert set(np.unique(s1.geometry_ids).tolist()) == {0, 1}
    np.testing.assert_array_equal(s1.X, s2.X)
    np.testing.assert_array_equal(s1.geometry_ids, s2.geometry_ids)

    # Proportional sampling sums to requested total (10 of 40)
    sp = extract_samples(
        r, gdf, "cls", sampling="proportional", n_samples=10, random_state=42
    )
    assert sp.n_samples == 10
    assert int(np.sum(sp.y == "a")) == 9
    assert int(np.sum(sp.y == "b")) == 1

    # max_per_class with sampling="all"
    sc = extract_samples(r, gdf, "cls", max_per_class=3, random_state=0)
    assert int(np.sum(sc.y == "a")) == 3
    assert int(np.sum(sc.y == "b")) == 3


def test_classification_uncertainty_metrics_exact() -> None:
    # Row 0: one-hot -> 0.0 for all methods
    # Row 1: uniform tie (3 classes) -> 1.0 for margin & entropy, 2/3 for least_conf
    # Row 2: [0.7, 0.2, 0.1]
    proba = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            [0.7, 0.2, 0.1],
        ],
        dtype=np.float32,
    )

    u_lc = _compute_classification_uncertainty(proba, "least_confidence")
    assert u_lc[0] == pytest.approx(0.0)
    assert u_lc[1] == pytest.approx(2.0 / 3.0)
    assert u_lc[2] == pytest.approx(0.3)

    u_margin = _compute_classification_uncertainty(proba, "margin")
    assert u_margin[0] == pytest.approx(0.0)
    assert u_margin[1] == pytest.approx(1.0)
    assert u_margin[2] == pytest.approx(0.5)

    u_ent = _compute_classification_uncertainty(proba, "entropy")
    assert u_ent[0] == pytest.approx(0.0)
    assert u_ent[1] == pytest.approx(1.0)
    expected_e2 = -(
        0.7 * math.log(0.7) + 0.2 * math.log(0.2) + 0.1 * math.log(0.1)
    ) / math.log(3.0)
    assert u_ent[2] == pytest.approx(expected_e2, abs=1e-6)


class _FixedProbaEstimator:
    """Stub sklearn-like classifier returning exact unquantized probabilities."""

    def __init__(self, probs: np.ndarray) -> None:
        self.classes_ = np.array([0, 1, 2], dtype=np.int64)
        self._probs = probs

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self._probs[: x.shape[0]], axis=1).astype(np.int32)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self._probs[: x.shape[0]]


class _NoProbaEstimator:
    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.zeros(x.shape[0], dtype=np.int32)


def test_predict_uint8_proba_unquantized_uncertainty_and_errors(tmp_path: Path) -> None:
    # 4 pixels (1 nodata, 3 valid)
    arr = np.ones((2, 2, 2), dtype=np.float32)
    arr[:, 0, 0] = -9999.0
    r = _make_raster(arr, nodata=-9999.0)
    in_path = write_raster(tmp_path / "in.tif", r.data, r.profile)

    # Deliberately choose probabilities where uint8 rounding loses precision
    raw_probs = np.array(
        [
            [0.504, 0.496, 0.0],
            [0.804, 0.196, 0.0],
            [0.333, 0.334, 0.333],
        ],
        dtype=np.float32,
    )
    model = RasterModel(
        estimator=_FixedProbaEstimator(raw_probs),
        task="classification",
        feature_names=("b1", "b2"),
        n_features=2,
        classes=("forest", "shrub", "open"),
        class_to_code={"forest": 0, "shrub": 1, "open": 2},
        code_to_class={0: "forest", 1: "shrub", 2: "open"},
        cv_folds=[],
        cv_summary={},
    )

    out_pred = tmp_path / "pred.tif"
    out_proba = tmp_path / "proba_u8.tif"
    out_uncert = tmp_path / "uncert.tif"

    predict_to_raster(
        model,
        in_path,
        out_pred,
        proba_path=out_proba,
        proba_dtype="uint8",
        uncertainty_path=out_uncert,
        uncertainty_method="margin",
        cog=True,
    )
    assert is_cog(out_proba)
    assert is_cog(out_uncert)

    proba_r = read_raster(out_proba)
    assert proba_r.data.dtype == np.uint8
    assert proba_r.nodata == 255
    assert all("0-100%" in (d or "") for d in proba_r.descriptions)
    assert np.all(proba_r.data[:, 0, 0] == 255)
    # 0.504 -> 50, 0.496 -> 50 (rounded ties!)
    assert int(proba_r.data[0, 0, 1]) == 50
    assert int(proba_r.data[1, 0, 1]) == 50

    with rasterio.open(out_proba) as ds:
        assert ds.tags().get("proba_scale") == "0-100"

    uncert_r = read_raster(out_uncert)
    assert uncert_r.data.dtype == np.float32
    assert float(uncert_r.data[0, 0, 0]) == -9999.0
    # Unquantized margin for [0.504, 0.496, 0.0] is 1 - 0.008 = 0.992 (NOT 1.0!)
    assert float(uncert_r.data[0, 0, 1]) == pytest.approx(0.992, abs=1e-4)

    # Validation errors
    with pytest.raises(ValueError, match="Unknown proba_dtype"):
        predict_to_raster(
            model,
            in_path,
            tmp_path / "p_bad.tif",
            proba_dtype="int16",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="Unknown uncertainty_method"):
        predict_to_raster(
            model,
            in_path,
            tmp_path / "u_bad.tif",
            uncertainty_method="gini",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="collides with"):
        predict_to_raster(
            model,
            in_path,
            in_path,
            overwrite=True,
        )

    with pytest.raises(ValueError, match="collides with"):
        predict_to_raster(
            model,
            in_path,
            tmp_path / "same.tif",
            proba_path=tmp_path / "same.tif",
        )

    with pytest.raises(FileExistsError):
        predict_to_raster(model, in_path, out_pred, overwrite=False)

    no_proba_model = RasterModel(
        estimator=_NoProbaEstimator(),
        task="classification",
        feature_names=("b1", "b2"),
        n_features=2,
        classes=("a", "b"),
        class_to_code={"a": 0, "b": 1},
        code_to_class={0: "a", 1: "b"},
        cv_folds=[],
        cv_summary={},
    )
    with pytest.raises(ValueError, match="predict_proba"):
        predict_to_raster(
            no_proba_model,
            in_path,
            tmp_path / "np.tif",
            uncertainty_path=tmp_path / "nu.tif",
        )

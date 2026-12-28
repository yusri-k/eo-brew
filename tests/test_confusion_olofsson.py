"""Unit tests for ConfusionMatrix, plot_confusion_matrix, and Olofsson (2014)."""

from __future__ import annotations

import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin, xy
from shapely.geometry import Point
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import confusion_matrix as sklearn_cm

import eo_brew as eb
from eo_brew.io import RasterData
from eo_brew.ml import (
    ConfusionMatrix,
    OlofssonResult,
    confusion_matrix,
    plot_confusion_matrix,
    validate_map,
)
from eo_brew.ml.confusion import _compute_olofsson


def test_confusion_matrix_axis_convention_matches_sklearn_transpose() -> None:
    y_true = ["forest", "forest", "forest", "water", "water", "urban"]
    y_pred = ["forest", "forest", "water", "water", "urban", "urban"]
    labels = ["forest", "water", "urban"]

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    sk = sklearn_cm(y_true, y_pred, labels=labels)

    assert isinstance(cm, ConfusionMatrix)
    np.testing.assert_array_equal(cm.counts, sk.T)
    assert cm.total == 6
    assert cm.shape == (3, 3)
    assert int(cm.sum()) == 6

    # Row = map/pred: forest=[2,0,0], water=[1,1,0], urban=[0,1,1]
    assert cm.row_totals.tolist() == [2, 2, 2]
    assert cm.col_totals.tolist() == [3, 2, 1]
    assert cm.overall_accuracy == pytest.approx(4.0 / 6.0)
    assert cm.users_accuracy == {
        "forest": pytest.approx(1.0),
        "water": pytest.approx(0.5),
        "urban": pytest.approx(0.5),
    }
    assert cm.producers_accuracy == {
        "forest": pytest.approx(2.0 / 3.0),
        "water": pytest.approx(0.5),
        "urban": pytest.approx(1.0),
    }
    assert cm.commission_error["water"] == pytest.approx(0.5)
    assert cm.omission_error["forest"] == pytest.approx(1.0 / 3.0)
    assert cm.kappa == pytest.approx(cohen_kappa_score(y_true, y_pred, labels=labels))
    assert cm.f1_per_class["forest"] == pytest.approx(2.0 * 1.0 * (2 / 3) / (5 / 3))
    assert cm.macro_f1 == pytest.approx(np.mean(list(cm.f1_per_class.values())))
    assert cm.weighted_f1 == pytest.approx(
        (
            3 * cm.f1_per_class["forest"]
            + 2 * cm.f1_per_class["water"]
            + 1 * cm.f1_per_class["urban"]
        )
        / 6.0
    )

    # Row-normalized diagonal equals UA; col-normalized diagonal equals PA.
    rn = cm.normalized("row")
    cn = cm.normalized("col")
    an = cm.normalized("all")
    np.testing.assert_allclose(np.diag(rn), [1.0, 0.5, 0.5])
    np.testing.assert_allclose(np.diag(cn), [2.0 / 3.0, 0.5, 1.0])
    assert an.sum() == pytest.approx(1.0)


def test_confusion_matrix_zero_division_returns_nan_and_exports(tmp_path: Path) -> None:
    counts = np.array([[2, 0], [0, 0]], dtype=np.int64)
    cm = ConfusionMatrix(counts=counts, labels=(0, 1), class_names={0: "A", 1: "B"})
    assert math.isnan(cm.users_accuracy[1])
    assert math.isnan(cm.producers_accuracy[1])
    assert math.isnan(cm.commission_error[1])
    assert math.isnan(cm.omission_error[1])
    assert math.isnan(cm.f1_per_class[1])
    assert math.isnan(cm.normalized("row")[1, 0])
    assert math.isnan(cm.normalized("col")[0, 1])

    text = str(cm)
    assert "rows = Map / Predicted, cols = Reference / True" in text
    assert "A" in text and "B" in text

    md = cm.to_markdown()
    assert "Map \\\\ Ref" in md
    assert "| A |" in md

    d = cm.to_dict()
    assert d["axis_convention"] == "rows=map/predicted, cols=reference/true"
    assert d["counts"] == [[2, 0], [0, 0]]

    csv_path = cm.to_csv(tmp_path / "cm.csv")
    csv_text = csv_path.read_text(encoding="utf-8")
    assert "map_pred\\ref_true" in csv_text
    assert "PA" in csv_text

    pandas = pytest.importorskip("pandas")
    df = cm.to_dataframe()
    assert isinstance(df, pandas.DataFrame)
    assert df.index.name == "map_predicted"
    assert df.columns.name == "reference_true"
    np.testing.assert_array_equal(df.to_numpy(), counts)


def test_plot_confusion_matrix_returns_fig_ax() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)

    cm = confusion_matrix(["a", "a", "b", "b"], ["a", "b", "b", "b"], labels=["a", "b"])
    fig, ax = plot_confusion_matrix(
        cm, normalize="row", show_margins=True, title="Test CM"
    )
    assert ax.get_ylabel() == "Map / Predicted"
    assert ax.get_xlabel() == "Reference / True"
    assert ax.get_title() == "Test CM"
    fig.canvas.draw()


def test_olofsson_matches_hand_computed_reference() -> None:
    """Verify Olofsson et al. (2014) equations against exact hand calculations."""
    # Two-class example:
    # Map counts N = {1: 800, 2: 200} -> N_tot = 1000, W = [0.8, 0.2]
    # Sample confusion matrix (rows = map, cols = ref):
    #   Map 1: [9, 1] (n_1. = 10) -> cond = [0.9, 0.1]
    #   Map 2: [2, 8] (n_2. = 10) -> cond = [0.2, 0.8]
    counts = np.array([[9, 1], [2, 8]], dtype=np.int64)
    cm = ConfusionMatrix(counts=counts, labels=(1, 2))
    ol = _compute_olofsson(cm, {1: 800, 2: 200}, pixel_area_ha=0.01, z_score=1.96)

    assert isinstance(ol, OlofssonResult)
    # p_hat = [[0.72, 0.08], [0.04, 0.16]]
    expected_p = np.array([[0.72, 0.08], [0.04, 0.16]])
    np.testing.assert_allclose(ol.proportions, expected_p, atol=1e-12)
    assert float(ol.proportions.sum()) == pytest.approx(1.0)
    assert sum(ol.area_px.values()) == pytest.approx(1000.0)
    assert sum(ol.area_ha.values()) == pytest.approx(10.0)

    # OA_hat = 0.72 + 0.16 = 0.88
    assert ol.overall_accuracy == pytest.approx(0.88)
    expected_oa_var = (0.8**2) * (0.9 * 0.1 / 9.0) + (0.2**2) * (0.8 * 0.2 / 9.0)
    assert ol.oa_se == pytest.approx(math.sqrt(expected_oa_var))
    assert ol.oa_ci == pytest.approx(1.96 * math.sqrt(expected_oa_var))

    # UA: U_1 = 0.9, U_2 = 0.8
    assert ol.users_accuracy[1] == pytest.approx(0.9)
    assert ol.ua_se[1] == pytest.approx(math.sqrt(0.9 * 0.1 / 9.0))
    assert ol.users_accuracy[2] == pytest.approx(0.8)
    assert ol.ua_se[2] == pytest.approx(math.sqrt(0.8 * 0.2 / 9.0))

    # Area prop: p_.1 = 0.76, p_.2 = 0.24
    assert ol.area_proportion[1] == pytest.approx(0.76)
    assert ol.area_proportion[2] == pytest.approx(0.24)
    expected_se_p1 = math.sqrt(
        (0.8**2) * (0.9 * 0.1 / 9.0) + (0.2**2) * (0.2 * 0.8 / 9.0)
    )
    assert ol.area_proportion_se[1] == pytest.approx(expected_se_p1)
    assert ol.area_ci_ha[1] == pytest.approx(1.96 * 1000.0 * expected_se_p1 * 0.01)

    # PA: P_1 = 0.72 / 0.76, P_2 = 0.16 / 0.24
    p1 = 0.72 / 0.76
    assert ol.producers_accuracy[1] == pytest.approx(p1)
    expected_pv1 = (
        (0.8**2) * ((1.0 - p1) ** 2) * (0.9 * 0.1 / 9.0)
        + (p1**2) * (0.2**2) * (0.2 * 0.8 / 9.0)
    ) / (0.76**2)
    assert ol.pa_se[1] == pytest.approx(math.sqrt(expected_pv1))
    assert "probability sample" in ol.sampling_assumption


def test_olofsson_single_sample_warning_and_unsampled_stratum() -> None:
    counts = np.array([[1, 0], [0, 3]], dtype=np.int64)
    cm = ConfusionMatrix(counts=counts, labels=(1, 2))
    with pytest.warns(UserWarning, match="n_i <= 1"):
        ol = _compute_olofsson(cm, {1: 50, 2: 50}, pixel_area_ha=0.01)
    assert math.isnan(ol.oa_se)
    assert math.isnan(ol.ua_se[1])
    assert not math.isnan(ol.ua_se[2])

    # Unsampled mapped stratum (W_1 > 0, n_1. = 0)
    counts_zero = np.array([[0, 0], [0, 4]], dtype=np.int64)
    cm_zero = ConfusionMatrix(counts=counts_zero, labels=(1, 2))
    with pytest.warns(UserWarning, match="zero reference samples"):
        ol_zero = _compute_olofsson(cm_zero, {1: 20, 2: 80}, pixel_area_ha=0.01)
    assert math.isnan(ol_zero.overall_accuracy)


def test_validate_map_geographic_crs_warns_and_returns_nan_ha() -> None:
    arr = np.ones((1, 10, 10), dtype=np.int32)
    arr[0, 5:, :] = 2
    crs = CRS.from_epsg(4326)
    transform = from_origin(110.0, 0.0, 0.001, 0.001)
    profile = {
        "driver": "GTiff",
        "dtype": "int32",
        "width": 10,
        "height": 10,
        "count": 1,
        "crs": crs,
        "transform": transform,
        "nodata": -9999,
    }
    map_r = RasterData(data=arr, profile=profile, crs=crs, transform=transform)
    pts = [(1, 1), (2, 2), (7, 1), (8, 2)]
    refs = [1, 1, 2, 2]
    geoms = [
        Point(*[float(v) for v in xy(transform, r, c, offset="center")]) for r, c in pts
    ]
    gdf = gpd.GeoDataFrame({"cls": refs}, geometry=geoms, crs=crs)

    with pytest.warns(UserWarning, match="projected CRS"):
        res = validate_map(map_r, gdf, target_col="cls")

    assert res.olofsson is not None
    assert math.isnan(res.olofsson.pixel_area_ha)
    assert math.isnan(res.olofsson.area_ha[1])
    assert res.olofsson.area_px[1] == pytest.approx(50.0)
    assert res.olofsson.area_px[2] == pytest.approx(50.0)

    # Backward compatibility: area_adjusted=False skips Olofsson calculation
    res_no_ol = validate_map(map_r, gdf, target_col="cls", area_adjusted=False)
    assert res_no_ol.olofsson is None
    assert isinstance(res_no_ol.confusion_matrix, ConfusionMatrix)


def test_ml_confusion_exports() -> None:
    assert {
        "ConfusionMatrix",
        "confusion_matrix",
        "plot_confusion_matrix",
        "OlofssonResult",
    }.issubset(set(eb.ml.__all__))

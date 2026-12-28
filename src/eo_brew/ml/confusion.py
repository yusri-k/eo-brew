"""Confusion matrix, plotting, and Olofsson (2014) area-adjusted accuracy utilities.

All confusion matrices in this module follow the remote sensing / Olofsson et al.
(2014) axis convention:

- **Rows (axis 0, index ``i``):** Map / predicted classes.
- **Columns (axis 1, index ``j``):** Reference / true classes.

This is the **transpose** of ``sklearn.metrics.confusion_matrix(y_true, y_pred)``
(which places true classes on rows and predicted classes on columns).
"""

from __future__ import annotations

import csv
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from eo_brew.io.raster import RasterData

_SAMPLING_NOTE = (
    "Unbiased area and confidence interval estimates assume a probability "
    "sample (e.g., stratified random or simple random sampling)."
)


def _safe_div(num: float, den: float) -> float:
    """Return ``num / den``, or ``NaN`` when ``den == 0`` or inputs are non-finite."""
    if not (math.isfinite(num) and math.isfinite(den)) or den == 0.0:
        return float("nan")
    return float(num / den)


def _format_display_label(
    label: Any,
    class_names: Mapping[Any, str] | None,
) -> str:
    """Format a class label using ``class_names`` if available."""
    if class_names is not None and label in class_names:
        return str(class_names[label])
    return str(label)


def _compute_f1(ua: float, pa: float) -> float:
    """Compute F1 score from User's Accuracy (precision) and Producer's (recall)."""
    if math.isnan(ua) or math.isnan(pa):
        return float("nan")
    denom = ua + pa
    if denom == 0.0:
        return float("nan")
    return float(2.0 * ua * pa / denom)


@dataclass
class ConfusionMatrix:
    """Remote-sensing confusion matrix (**rows = map/pred, cols = ref/true**).

    Parameters
    ----------
    counts : np.ndarray
        2D integer array of shape ``(q, q)`` where ``counts[i, j]`` is the
        number of samples mapped as class ``i`` (row) with reference class
        ``j`` (column).
    labels : tuple[Any, ...]
        Ordered class labels corresponding to rows and columns.
    class_names : dict[Any, str] | None, optional
        Optional human-readable display names keyed by class label.
    proportions : np.ndarray | None, optional
        Optional 2D ``float64`` array of estimated area proportions
        ``p_hat_ij`` matching ``counts.shape``.
    """

    counts: np.ndarray
    labels: tuple[Any, ...]
    class_names: dict[Any, str] | None = None
    proportions: np.ndarray | None = None

    def __post_init__(self) -> None:
        arr = np.asarray(self.counts, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            msg = f"counts must be a square 2D array, got shape {arr.shape}."
            raise ValueError(msg)
        if arr.shape[0] != len(self.labels):
            msg = (
                f"counts shape {arr.shape} does not match "
                f"labels length ({len(self.labels)})."
            )
            raise ValueError(msg)
        if np.any(arr < 0):
            msg = "counts must be non-negative integers."
            raise ValueError(msg)
        self.counts = arr
        if self.proportions is not None:
            p = np.asarray(self.proportions, dtype=np.float64)
            if p.shape != arr.shape:
                msg = (
                    f"proportions shape {p.shape} does not match "
                    f"counts shape {arr.shape}."
                )
                raise ValueError(msg)
            self.proportions = p

    @property
    def shape(self) -> tuple[int, int]:
        """Shape ``(n_classes, n_classes)`` of the confusion matrix."""
        return (int(self.counts.shape[0]), int(self.counts.shape[1]))

    @property
    def total(self) -> int:
        """Total sample count across all cells."""
        return int(self.counts.sum())

    @property
    def row_totals(self) -> np.ndarray:
        """1D ``int64`` row sums ``n_i.`` (map / predicted totals)."""
        return np.asarray(self.counts.sum(axis=1), dtype=np.int64)

    @property
    def col_totals(self) -> np.ndarray:
        """1D ``int64`` column sums ``n_.j`` (reference / true totals)."""
        return np.asarray(self.counts.sum(axis=0), dtype=np.int64)

    def sum(self, axis: int | None = None) -> Any:
        """Sum counts over the matrix or along ``axis`` (NumPy-compatible helper)."""
        return self.counts.sum(axis=axis)

    def __array__(self, dtype: Any = None) -> np.ndarray:
        """Return underlying integer counts array for NumPy interoperability."""
        return np.asarray(self.counts, dtype=dtype)

    @property
    def overall_accuracy(self) -> float:
        """Sample overall accuracy (``trace / total``), or ``NaN`` if empty."""
        return _safe_div(float(np.trace(self.counts)), float(self.total))

    @property
    def users_accuracy(self) -> dict[Any, float]:
        """Per-class User's Accuracy (precision, row-based: ``n_ii / n_i.``)."""
        diag = np.diag(self.counts)
        rows = self.row_totals
        return {
            lbl: _safe_div(float(diag[i]), float(rows[i]))
            for i, lbl in enumerate(self.labels)
        }

    @property
    def producers_accuracy(self) -> dict[Any, float]:
        """Per-class Producer's Accuracy (recall, col-based: ``n_jj / n_.j``)."""
        diag = np.diag(self.counts)
        cols = self.col_totals
        return {
            lbl: _safe_div(float(diag[j]), float(cols[j]))
            for j, lbl in enumerate(self.labels)
        }

    @property
    def commission_error(self) -> dict[Any, float]:
        """Per-class commission error (``1 - UA``)."""
        return {
            lbl: float("nan") if math.isnan(ua) else float(1.0 - ua)
            for lbl, ua in self.users_accuracy.items()
        }

    @property
    def omission_error(self) -> dict[Any, float]:
        """Per-class omission error (``1 - PA``)."""
        return {
            lbl: float("nan") if math.isnan(pa) else float(1.0 - pa)
            for lbl, pa in self.producers_accuracy.items()
        }

    @property
    def kappa(self) -> float:
        """Cohen's kappa coefficient, or ``NaN`` when undefined."""
        n = float(self.total)
        if n == 0.0:
            return float("nan")
        po = float(np.trace(self.counts)) / n
        pe = float(np.dot(self.row_totals, self.col_totals)) / (n * n)
        denom = 1.0 - pe
        if denom == 0.0:
            return float("nan")
        return float((po - pe) / denom)

    @property
    def f1_per_class(self) -> dict[Any, float]:
        """Per-class F1 score computed from UA and PA."""
        ua_map = self.users_accuracy
        pa_map = self.producers_accuracy
        return {lbl: _compute_f1(ua_map[lbl], pa_map[lbl]) for lbl in self.labels}

    @property
    def macro_f1(self) -> float:
        """Unweighted mean F1 across classes with finite F1, or ``NaN``."""
        vals = [v for v in self.f1_per_class.values() if not math.isnan(v)]
        if not vals:
            return float("nan")
        return float(np.mean(vals))

    @property
    def weighted_f1(self) -> float:
        """Support-weighted (reference column totals) F1, or ``NaN``."""
        cols = self.col_totals
        f1_map = self.f1_per_class
        num = 0.0
        den = 0.0
        for j, lbl in enumerate(self.labels):
            f1 = f1_map[lbl]
            sup = float(cols[j])
            if sup > 0.0 and not math.isnan(f1):
                num += sup * f1
                den += sup
        return _safe_div(num, den)

    def normalized(self, mode: Literal["row", "col", "all"] = "row") -> np.ndarray:
        """Return normalized matrix as ``float64`` array with ``NaN`` on zero denom.

        Parameters
        ----------
        mode : {"row", "col", "all"}, optional
            Normalization axis: ``"row"`` (divides by map/predicted totals;
            diagonal is UA), ``"col"`` (divides by reference/true totals;
            diagonal is PA), or ``"all"`` (divides by grand total).
        """
        arr = self.counts.astype(np.float64)
        if mode == "row":
            denom = self.row_totals.astype(np.float64)[:, np.newaxis]
            with np.errstate(divide="ignore", invalid="ignore"):
                out = np.where(denom > 0.0, arr / denom, np.nan)
            return np.asarray(out, dtype=np.float64)
        if mode == "col":
            denom = self.col_totals.astype(np.float64)[np.newaxis, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                out = np.where(denom > 0.0, arr / denom, np.nan)
            return np.asarray(out, dtype=np.float64)
        if mode == "all":
            tot = float(self.total)
            if tot == 0.0:
                return np.full(arr.shape, np.nan, dtype=np.float64)
            return arr / tot
        msg = f"mode must be 'row', 'col', or 'all', got {mode!r}."
        raise ValueError(msg)

    def _display_names(self) -> list[str]:
        return [_format_display_label(lbl, self.class_names) for lbl in self.labels]

    def __str__(self) -> str:
        """Return a readable table labeled with map rows and reference columns."""
        names = self._display_names()
        ua_map = self.users_accuracy
        pa_map = self.producers_accuracy
        rows = self.row_totals
        cols = self.col_totals

        col_w = max(8, *(len(n) for n in names))
        label_w = max(14, *(len(n) for n in names))

        corner = "Map \\ Ref"
        lines = [
            "ConfusionMatrix (rows = Map / Predicted, cols = Reference / True)",
            f"{corner:<{label_w}s} "
            + " ".join(f"{n:>{col_w}s}" for n in names)
            + f" {'Total':>7s} {'UA':>8s}",
        ]
        for i, lbl in enumerate(self.labels):
            ua = ua_map[lbl]
            ua_s = f"{ua:.4f}" if not math.isnan(ua) else "nan"
            row_cells = " ".join(
                f"{int(self.counts[i, j]):>{col_w}d}" for j in range(len(self.labels))
            )
            lines.append(
                f"{names[i]:<{label_w}s} {row_cells} {int(rows[i]):>7d} {ua_s:>8s}"
            )
        tot_cells = " ".join(
            f"{int(cols[j]):>{col_w}d}" for j in range(len(self.labels))
        )
        lines.append(f"{'Total':<{label_w}s} {tot_cells} {self.total:>7d} {'':>8s}")
        pa_cells = " ".join(
            f"{pa_map[lbl]:>{col_w}.4f}"
            if not math.isnan(pa_map[lbl])
            else f"{'nan':>{col_w}s}"
            for lbl in self.labels
        )
        oa_s = (
            f"{self.overall_accuracy:.4f}"
            if not math.isnan(self.overall_accuracy)
            else "nan"
        )
        lines.append(f"{'PA':<{label_w}s} {pa_cells} {'OA=':>7s} {oa_s:>8s}")
        return "\n".join(lines)

    def to_markdown(self) -> str:
        """Export the confusion matrix as a GitHub-flavored Markdown table."""
        names = self._display_names()
        ua_map = self.users_accuracy
        pa_map = self.producers_accuracy
        rows = self.row_totals
        cols = self.col_totals

        header = ["Map \\\\ Ref", *names, "Total", "UA"]
        sep = ["---", *("---:" for _ in names), "---:", "---:"]
        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(sep) + " |",
        ]
        for i, lbl in enumerate(self.labels):
            ua = ua_map[lbl]
            ua_s = f"{ua:.4f}" if not math.isnan(ua) else "NaN"
            cells = [str(int(self.counts[i, j])) for j in range(len(self.labels))]
            lines.append(
                f"| {names[i]} | "
                + " | ".join([*cells, str(int(rows[i])), ua_s])
                + " |"
            )
        tot_cells = [str(int(cols[j])) for j in range(len(self.labels))]
        lines.append(
            "| Total | " + " | ".join([*tot_cells, str(self.total), ""]) + " |"
        )
        pa_cells = [
            f"{pa_map[lbl]:.4f}" if not math.isnan(pa_map[lbl]) else "NaN"
            for lbl in self.labels
        ]
        oa_s = (
            f"{self.overall_accuracy:.4f}"
            if not math.isnan(self.overall_accuracy)
            else "NaN"
        )
        lines.append("| PA | " + " | ".join([*pa_cells, "", f"OA={oa_s}"]) + " |")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Export counts, axis convention metadata, and metrics as a plain dict."""
        data: dict[str, Any] = {
            "axis_convention": "rows=map/predicted, cols=reference/true",
            "labels": list(self.labels),
            "class_names": dict(self.class_names)
            if self.class_names is not None
            else None,
            "counts": self.counts.tolist(),
            "row_totals": self.row_totals.tolist(),
            "col_totals": self.col_totals.tolist(),
            "total": self.total,
            "overall_accuracy": self.overall_accuracy,
            "kappa": self.kappa,
            "users_accuracy": self.users_accuracy,
            "producers_accuracy": self.producers_accuracy,
            "commission_error": self.commission_error,
            "omission_error": self.omission_error,
            "f1_per_class": self.f1_per_class,
            "macro_f1": self.macro_f1,
            "weighted_f1": self.weighted_f1,
        }
        if self.proportions is not None:
            data["proportions"] = self.proportions.tolist()
        return data

    def to_csv(self, path: str | Path) -> Path:
        """Write the labeled confusion matrix (with Total/UA/PA margins) to CSV."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        names = self._display_names()
        ua_map = self.users_accuracy
        pa_map = self.producers_accuracy
        rows = self.row_totals
        cols = self.col_totals

        with out_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["map_pred\\ref_true", *names, "Total", "UA"])
            for i, lbl in enumerate(self.labels):
                ua = ua_map[lbl]
                writer.writerow(
                    [
                        names[i],
                        *(int(self.counts[i, j]) for j in range(len(self.labels))),
                        int(rows[i]),
                        f"{ua:.6f}" if not math.isnan(ua) else "",
                    ]
                )
            writer.writerow(["Total", *(int(c) for c in cols), self.total, ""])
            writer.writerow(
                [
                    "PA",
                    *(
                        f"{pa_map[lbl]:.6f}" if not math.isnan(pa_map[lbl]) else ""
                        for lbl in self.labels
                    ),
                    "",
                    f"{self.overall_accuracy:.6f}"
                    if not math.isnan(self.overall_accuracy)
                    else "",
                ]
            )
        return out_path

    def to_dataframe(self) -> Any:
        """Return a labeled ``pandas.DataFrame`` (rows=map/pred, cols=ref/true)."""
        try:
            import pandas as pd
        except ImportError as exc:
            msg = (
                "pandas is required for ConfusionMatrix.to_dataframe(). "
                "Install it with: pip install pandas"
            )
            raise ImportError(msg) from exc

        names = self._display_names()
        df = pd.DataFrame(
            self.counts.copy(),
            index=pd.Index(names, name="map_predicted"),
            columns=pd.Index(names, name="reference_true"),
        )
        return df


def confusion_matrix(
    y_true: Sequence[Any] | np.ndarray,
    y_pred: Sequence[Any] | np.ndarray,
    *,
    labels: Sequence[Any] | None = None,
    class_names: Mapping[Any, str] | None = None,
) -> ConfusionMatrix:
    """Compute a remote-sensing confusion matrix (**rows=map/pred, cols=ref/true**).

    Parameters
    ----------
    y_true : Sequence | np.ndarray
        1D ground-truth / reference class labels.
    y_pred : Sequence | np.ndarray
        1D predicted / map class labels.
    labels : Sequence | None, optional
        Optional ordered class labels. Defaults to sorted union of observed
        labels in ``y_true`` and ``y_pred``.
    class_names : Mapping[Any, str] | None, optional
        Optional mapping from class labels to human-readable display names.

    Returns
    -------
    ConfusionMatrix
        Confusion matrix with ``counts == sklearn_cm(y_true, y_pred).T``.
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.ndim != 1 or yp.ndim != 1:
        msg = f"y_true and y_pred must be 1D arrays, got {yt.ndim}D and {yp.ndim}D."
        raise ValueError(msg)
    if yt.shape[0] != yp.shape[0]:
        msg = (
            f"y_true ({yt.shape[0]}) and y_pred ({yp.shape[0]}) "
            "must have the same length."
        )
        raise ValueError(msg)

    if labels is not None:
        label_tuple = tuple(labels)
    else:
        label_tuple = tuple(sorted(set(yt.tolist()) | set(yp.tolist())))

    q = len(label_tuple)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(label_tuple)}
    counts = np.zeros((q, q), dtype=np.int64)

    for true_val, pred_val in zip(yt.tolist(), yp.tolist(), strict=True):
        row = label_to_idx.get(pred_val)
        col = label_to_idx.get(true_val)
        if row is not None and col is not None:
            counts[row, col] += 1

    names_dict = dict(class_names) if class_names is not None else None
    return ConfusionMatrix(counts=counts, labels=label_tuple, class_names=names_dict)


def plot_confusion_matrix(
    cm: ConfusionMatrix,
    *,
    normalize: Literal["row", "col", "all"] | None = None,
    show_margins: bool = True,
    ax: Any = None,
    cmap: str = "Blues",
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> tuple[Any, Any]:
    """Plot a :class:`ConfusionMatrix` using lazily imported ``matplotlib``.

    Displays **Map / Predicted** classes on the y-axis and **Reference / True**
    classes on the x-axis. Does **not** call ``plt.show()``.

    Parameters
    ----------
    cm : ConfusionMatrix
        Confusion matrix to visualize.
    normalize : {"row", "col", "all"} | None, optional
        If provided, colors cells by normalized proportions and displays
        percentages alongside integer counts.
    show_margins : bool, optional
        If ``True``, draws a User's Accuracy (UA) column on the right and a
        Producer's Accuracy (PA) row at the bottom, by default ``True``.
    ax : matplotlib.axes.Axes | None, optional
        Optional existing axes to draw onto.
    cmap : str, optional
        Matplotlib colormap name, by default ``"Blues"``.
    title : str | None, optional
        Optional plot title.
    figsize : tuple[float, float] | None, optional
        Figure size ``(width, height)`` when creating a new figure.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        The ``(fig, ax)`` pair.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        msg = (
            "matplotlib is required for plot_confusion_matrix(). "
            "Install it with: pip install matplotlib"
        )
        raise ImportError(msg) from exc

    q = len(cm.labels)
    names = cm._display_names()
    counts = cm.counts.astype(np.float64)
    norm_arr = cm.normalized(normalize) if normalize is not None else None
    display_data = norm_arr if norm_arr is not None else counts

    if ax is None:
        size = (
            figsize
            if figsize is not None
            else (max(5.5, q * 1.1 + 1.5), max(4.5, q * 0.95 + 1.2))
        )
        fig, ax = plt.subplots(figsize=size)
    else:
        fig = ax.figure

    im = ax.imshow(display_data, interpolation="nearest", cmap=cmap)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    finite_vals = display_data[np.isfinite(display_data)]
    thresh = (
        float(np.min(finite_vals) + np.max(finite_vals)) / 2.0
        if finite_vals.size > 0
        else 0.0
    )

    for i in range(q):
        for j in range(q):
            cnt = int(cm.counts[i, j])
            val = float(display_data[i, j])
            if norm_arr is not None:
                pct_str = f"{val * 100.0:.1f}%" if not math.isnan(val) else "NaN"
                text = f"{cnt}\n({pct_str})"
            else:
                text = f"{cnt}"
            color = "white" if (not math.isnan(val) and val > thresh) else "black"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9)

    if show_margins:
        ua_map = cm.users_accuracy
        pa_map = cm.producers_accuracy
        # Extend axis limits slightly to host UA column (right) and PA row (bottom)
        ax.set_xlim(-0.5, q + 0.5)
        ax.set_ylim(q + 0.5, -0.5)
        x_ticks = list(range(q + 1))
        x_labels = [*names, "UA"]
        y_ticks = list(range(q + 1))
        y_labels = [*names, "PA"]
        for i, lbl in enumerate(cm.labels):
            ua = ua_map[lbl]
            txt = f"{ua * 100.0:.1f}%" if not math.isnan(ua) else "NaN"
            ax.text(
                q,
                i,
                txt,
                ha="center",
                va="center",
                color="#222222",
                fontsize=9,
                fontweight="bold",
            )
        for j, lbl in enumerate(cm.labels):
            pa = pa_map[lbl]
            txt = f"{pa * 100.0:.1f}%" if not math.isnan(pa) else "NaN"
            ax.text(
                j,
                q,
                txt,
                ha="center",
                va="center",
                color="#222222",
                fontsize=9,
                fontweight="bold",
            )
        oa = cm.overall_accuracy
        oa_txt = f"OA\n{oa * 100.0:.1f}%" if not math.isnan(oa) else "OA\nNaN"
        ax.text(
            q,
            q,
            oa_txt,
            ha="center",
            va="center",
            color="#222222",
            fontsize=8,
            fontweight="bold",
        )
        ax.axvline(q - 0.5, color="black", linewidth=1.2)
        ax.axhline(q - 0.5, color="black", linewidth=1.2)
    else:
        x_ticks = list(range(q))
        x_labels = names
        y_ticks = list(range(q))
        y_labels = names

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, rotation=30, ha="right")
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Reference / True")
    ax.set_ylabel("Map / Predicted")
    ax.set_title(
        title
        if title is not None
        else "Confusion Matrix (rows = Map / Predicted, cols = Reference / True)"
    )
    fig.tight_layout()
    return fig, ax


@dataclass
class OlofssonResult:
    """Area-adjusted accuracy and area estimates following Olofsson et al. (2014).

    Unbiased area and confidence interval estimates assume a probability sample
    (e.g., stratified random or simple random sampling).

    Attributes
    ----------
    labels : tuple[Any, ...]
        Ordered class labels.
    class_names : dict[Any, str] | None
        Optional display names keyed by class label.
    z_score : float
        Normal quantile used for confidence intervals (default ``1.96`` for 95%).
    map_pixel_counts : dict[Any, int]
        Full mapped raster pixel counts ``N_i`` per stratum (excluding NoData).
    total_pixels : int
        Total valid mapped pixels ``N_tot = sum_i(N_i)``.
    weights : dict[Any, float]
        Stratum map area weights ``W_i = N_i / N_tot``.
    pixel_area_ha : float
        Single-pixel area in hectares (``NaN`` if CRS is geographic/unprojected
        and no explicit ``pixel_area_ha`` was provided).
    proportions : np.ndarray
        2D ``float64`` error matrix of estimated area proportions ``p_hat_ij``
        (**rows = map/predicted, cols = reference/true**).
    overall_accuracy : float
        Area-adjusted overall accuracy ``OA_hat``.
    oa_se : float
        Standard error ``SE(OA_hat)``.
    oa_ci : float
        Confidence interval half-width ``z_score * SE(OA_hat)``.
    users_accuracy : dict[Any, float]
        Per-class User's Accuracy ``U_i``.
    ua_se : dict[Any, float]
        Per-class standard error ``SE(U_i)``.
    ua_ci : dict[Any, float]
        Per-class CI half-width ``z_score * SE(U_i)``.
    producers_accuracy : dict[Any, float]
        Per-class Producer's Accuracy ``P_j``.
    pa_se : dict[Any, float]
        Per-class standard error ``SE(P_j)``.
    pa_ci : dict[Any, float]
        Per-class CI half-width ``z_score * SE(P_j)``.
    area_proportion : dict[Any, float]
        Estimated reference area proportion ``p_hat_.j`` per class.
    area_proportion_se : dict[Any, float]
        Standard error ``SE(p_hat_.j)``.
    area_px : dict[Any, float]
        Estimated unbiased area in pixels per reference class.
    area_se_px : dict[Any, float]
        Standard error of estimated area in pixels.
    area_ci_px : dict[Any, float]
        Confidence interval half-width of estimated area in pixels.
    area_ha : dict[Any, float]
        Estimated unbiased area in hectares (``NaN`` if pixel area unknown).
    area_se_ha : dict[Any, float]
        Standard error of estimated area in hectares.
    area_ci_ha : dict[Any, float]
        Confidence interval half-width of estimated area in hectares.
    sampling_assumption : str
        Explicit reminder of the probability-sampling assumption.
    """

    labels: tuple[Any, ...]
    class_names: dict[Any, str] | None
    z_score: float
    map_pixel_counts: dict[Any, int]
    total_pixels: int
    weights: dict[Any, float]
    pixel_area_ha: float
    proportions: np.ndarray
    overall_accuracy: float
    oa_se: float
    oa_ci: float
    users_accuracy: dict[Any, float]
    ua_se: dict[Any, float]
    ua_ci: dict[Any, float]
    producers_accuracy: dict[Any, float]
    pa_se: dict[Any, float]
    pa_ci: dict[Any, float]
    area_proportion: dict[Any, float]
    area_proportion_se: dict[Any, float]
    area_px: dict[Any, float]
    area_se_px: dict[Any, float]
    area_ci_px: dict[Any, float]
    area_ha: dict[Any, float]
    area_se_ha: dict[Any, float]
    area_ci_ha: dict[Any, float]
    sampling_assumption: str = _SAMPLING_NOTE

    def summary(self) -> str:
        """Return a formatted summary of area-adjusted accuracies and areas."""
        oa_s = (
            f"{self.overall_accuracy:.4f} ± {self.oa_ci:.4f}"
            if not math.isnan(self.overall_accuracy)
            else "NaN"
        )
        header = (
            f"  {'Class':<14s} {'UA ± CI':>16s} {'PA ± CI':>16s} "
            f"{'Area (px)':>14s} {'Area (ha)':>16s}"
        )
        lines = [
            f"OlofssonResult (z={self.z_score:.2f}, total_pixels={self.total_pixels})",
            f"  Overall Accuracy (area-adjusted): {oa_s}",
            header,
        ]
        for lbl in self.labels:
            name = _format_display_label(lbl, self.class_names)
            ua, uci = self.users_accuracy[lbl], self.ua_ci[lbl]
            pa, pci = self.producers_accuracy[lbl], self.pa_ci[lbl]
            apx, aha, aha_ci = (
                self.area_px[lbl],
                self.area_ha[lbl],
                self.area_ci_ha[lbl],
            )
            ua_s = (
                f"{ua:.3f}±{uci:.3f}"
                if not (math.isnan(ua) or math.isnan(uci))
                else f"{ua:.3f}±nan"
            )
            pa_s = (
                f"{pa:.3f}±{pci:.3f}"
                if not (math.isnan(pa) or math.isnan(pci))
                else f"{pa:.3f}±nan"
            )
            apx_s = f"{apx:,.1f}" if not math.isnan(apx) else "NaN"
            aha_s = (
                f"{aha:,.2f}±{aha_ci:,.2f}"
                if not (math.isnan(aha) or math.isnan(aha_ci))
                else "NaN"
            )
            lines.append(
                f"  {name:<14s} {ua_s:>16s} {pa_s:>16s} {apx_s:>14s} {aha_s:>16s}"
            )
        lines.append(f"Note: {self.sampling_assumption}")
        return "\n".join(lines)


def _compute_olofsson(
    cm: ConfusionMatrix,
    map_pixel_counts: Mapping[Any, int],
    *,
    pixel_area_ha: float | None,
    z_score: float = 1.96,
) -> OlofssonResult:
    """Compute Olofsson et al. (2014) unbiased accuracy and area estimates."""
    labels = cm.labels
    q = len(labels)
    n = cm.counts.astype(np.float64)
    n_row = n.sum(axis=1)  # n_i.

    total_pixels = int(sum(int(map_pixel_counts.get(lbl, 0)) for lbl in labels))
    if total_pixels <= 0:
        msg = (
            "Map raster contains no valid pixels for Olofsson area-adjusted estimation."
        )
        raise ValueError(msg)

    w_arr = np.array(
        [float(map_pixel_counts.get(lbl, 0)) / float(total_pixels) for lbl in labels],
        dtype=np.float64,
    )

    # Check strata with zero or single samples.
    unsampled_mapped = [
        labels[i] for i in range(q) if w_arr[i] > 0.0 and n_row[i] == 0.0
    ]
    if unsampled_mapped:
        warnings.warn(
            "Mapped class(es) with zero reference samples detected "
            f"({unsampled_mapped!r}); area-adjusted estimates involving them "
            "will be NaN.",
            UserWarning,
            stacklevel=3,
        )
    single_sample_mapped = [
        labels[i] for i in range(q) if w_arr[i] > 0.0 and n_row[i] == 1.0
    ]
    if single_sample_mapped:
        warnings.warn(
            "Mapped class(es) with n_i <= 1 detected "
            f"({single_sample_mapped!r}); variance/SE/CI will be NaN for those strata.",
            UserWarning,
            stacklevel=3,
        )

    # Conditional proportions p_ij_cond = n_ij / n_i.
    cond = np.full((q, q), np.nan, dtype=np.float64)
    for i in range(q):
        if n_row[i] > 0.0:
            cond[i, :] = n[i, :] / n_row[i]

    # Estimated area proportion matrix p_hat_ij = W_i * (n_ij / n_i.)
    p_hat = np.zeros((q, q), dtype=np.float64)
    for i in range(q):
        if w_arr[i] == 0.0:
            p_hat[i, :] = 0.0
        elif n_row[i] == 0.0:
            p_hat[i, :] = np.nan
        else:
            p_hat[i, :] = w_arr[i] * cond[i, :]

    # Reference area proportions p_hat_.j = sum_i(p_hat_ij)
    p_col = p_hat.sum(axis=0)

    # Per-stratum User's Accuracy U_i and variance V(U_i)
    u_arr = np.full(q, np.nan, dtype=np.float64)
    u_var = np.full(q, np.nan, dtype=np.float64)
    for i in range(q):
        if n_row[i] > 0.0:
            u_val = float(cond[i, i])
            u_arr[i] = u_val
            if n_row[i] > 1.0:
                u_var[i] = u_val * (1.0 - u_val) / (n_row[i] - 1.0)

    # Overall accuracy OA_hat = sum_j(p_hat_jj) and V(OA_hat)
    oa_hat = float(np.sum(np.diag(p_hat)))
    oa_var_terms = [
        (w_arr[i] ** 2) * u_var[i] if w_arr[i] > 0.0 else 0.0 for i in range(q)
    ]
    oa_var = float(sum(oa_var_terms))
    oa_se = math.sqrt(max(0.0, oa_var)) if not math.isnan(oa_var) else float("nan")
    oa_ci = z_score * oa_se if not math.isnan(oa_se) else float("nan")

    # Producer's Accuracy P_j and variance V(P_j)
    p_arr = np.full(q, np.nan, dtype=np.float64)
    p_se = np.full(q, np.nan, dtype=np.float64)
    p_ci = np.full(q, np.nan, dtype=np.float64)

    # Area proportion SE(p_hat_.j)
    p_col_se = np.full(q, np.nan, dtype=np.float64)
    for j in range(q):
        se_var = 0.0
        has_nan = False
        for i in range(q):
            if w_arr[i] == 0.0:
                continue
            if n_row[i] <= 1.0:
                has_nan = True
                break
            se_var += (
                (w_arr[i] ** 2) * cond[i, j] * (1.0 - cond[i, j]) / (n_row[i] - 1.0)
            )
        p_col_se[j] = float("nan") if has_nan else math.sqrt(max(0.0, se_var))

        pj_den = float(p_col[j])
        if not math.isnan(pj_den) and pj_den > 0.0:
            pj_val = float(p_hat[j, j]) / pj_den
            p_arr[j] = pj_val
            if not math.isnan(u_var[j]) or w_arr[j] == 0.0:
                term1 = (
                    (w_arr[j] ** 2) * ((1.0 - pj_val) ** 2) * u_var[j]
                    if w_arr[j] > 0.0
                    else 0.0
                )
                term2 = 0.0
                bad_other = False
                for i in range(q):
                    if i == j or w_arr[i] == 0.0:
                        continue
                    if n_row[i] <= 1.0:
                        bad_other = True
                        break
                    term2 += (
                        (w_arr[i] ** 2)
                        * cond[i, j]
                        * (1.0 - cond[i, j])
                        / (n_row[i] - 1.0)
                    )
                if not bad_other:
                    pv = (term1 + (pj_val**2) * term2) / (pj_den**2)
                    p_se[j] = math.sqrt(max(0.0, pv))
                    p_ci[j] = z_score * p_se[j]

    u_se = np.array(
        [math.sqrt(max(0.0, v)) if not math.isnan(v) else float("nan") for v in u_var],
        dtype=np.float64,
    )
    u_ci = z_score * u_se

    px_area = float(pixel_area_ha) if pixel_area_ha is not None else float("nan")
    tot_f = float(total_pixels)
    area_px = {labels[j]: float(tot_f * p_col[j]) for j in range(q)}
    area_se_px = {labels[j]: float(tot_f * p_col_se[j]) for j in range(q)}
    area_ci_px = {labels[j]: float(z_score * tot_f * p_col_se[j]) for j in range(q)}

    area_ha = {lbl: float(area_px[lbl] * px_area) for lbl in labels}
    area_se_ha = {lbl: float(area_se_px[lbl] * px_area) for lbl in labels}
    area_ci_ha = {lbl: float(area_ci_px[lbl] * px_area) for lbl in labels}

    return OlofssonResult(
        labels=labels,
        class_names=dict(cm.class_names) if cm.class_names is not None else None,
        z_score=float(z_score),
        map_pixel_counts={
            labels[i]: int(map_pixel_counts.get(labels[i], 0)) for i in range(q)
        },
        total_pixels=total_pixels,
        weights={labels[i]: float(w_arr[i]) for i in range(q)},
        pixel_area_ha=px_area,
        proportions=p_hat,
        overall_accuracy=oa_hat,
        oa_se=oa_se,
        oa_ci=oa_ci,
        users_accuracy={labels[i]: float(u_arr[i]) for i in range(q)},
        ua_se={labels[i]: float(u_se[i]) for i in range(q)},
        ua_ci={labels[i]: float(u_ci[i]) for i in range(q)},
        producers_accuracy={labels[j]: float(p_arr[j]) for j in range(q)},
        pa_se={labels[j]: float(p_se[j]) for j in range(q)},
        pa_ci={labels[j]: float(p_ci[j]) for j in range(q)},
        area_proportion={labels[j]: float(p_col[j]) for j in range(q)},
        area_proportion_se={labels[j]: float(p_col_se[j]) for j in range(q)},
        area_px=area_px,
        area_se_px=area_se_px,
        area_ci_px=area_ci_px,
        area_ha=area_ha,
        area_se_ha=area_se_ha,
        area_ci_ha=area_ci_ha,
    )


def _count_map_pixels(
    map_1band: RasterData,
    *,
    code_to_class: Mapping[int, Any] | None,
) -> dict[Any, int]:
    """Count valid pixels per class across the full mapped raster (excl. NoData)."""
    band = map_1band.data[0]
    if isinstance(band, np.ma.MaskedArray):
        valid = ~np.asarray(np.ma.getmaskarray(band), dtype=bool)
        raw = np.asarray(band.data)
    else:
        raw = np.asarray(band)
        valid = np.ones(raw.shape, dtype=bool)

    nd = map_1band.nodata
    if np.issubdtype(raw.dtype, np.floating):
        valid &= np.isfinite(raw)
    if nd is not None and not (
        isinstance(nd, (float, np.floating)) and math.isnan(float(nd))
    ):
        valid &= raw != nd

    vals = raw[valid]
    if vals.size == 0:
        return {}

    uniq, cnts = np.unique(vals, return_counts=True)
    out: dict[Any, int] = {}
    for u, c in zip(uniq.tolist(), cnts.tolist(), strict=True):
        if code_to_class is not None:
            key = int(round(u))
            if key not in code_to_class:
                continue
            cls_label = code_to_class[key]
        else:
            cls_label = u
        out[cls_label] = out.get(cls_label, 0) + int(c)
    return out

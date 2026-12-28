"""Memory-safe two-pass windowed Principal Component Analysis for rasters."""

from __future__ import annotations

import contextlib
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import rasterio.shutil
from rasterio.windows import Window
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from eo_brew._internal import RasterInput
from eo_brew.io.raster import RasterData


@dataclass
class PCAResult:
    """Results and fitted estimator from windowed Principal Component Analysis.

    Parameters
    ----------
    estimator : Any
        Fitted ``sklearn.decomposition.PCA`` or
        ``Pipeline([("scaler", StandardScaler()), ("pca", PCA(...))])``.
    n_components : int
        Number of retained principal components.
    feature_names : tuple[str, ...]
        Input raster band names.
    explained_variance_ratio : np.ndarray
        1D ``float64`` array of variance ratios explained by each component.
    cumulative_variance_ratio : np.ndarray
        1D ``float64`` cumulative sum of ``explained_variance_ratio``.
    components : np.ndarray
        2D ``float64`` loading matrix of shape ``(n_components, n_features)``.
    n_samples_fit : int
        Number of valid pixels sampled to fit PCA.
    raster : RasterData | None, optional
        In-memory ``float32`` PC raster when ``out_path is None``.
    out_path : Path | None, optional
        Output file path when ``out_path`` is provided.
    explained_variance : np.ndarray | None, optional
        1D ``float64`` eigenvalues (variance explained by each component).
        Used to compute :attr:`loadings`. Populated automatically by
        :func:`raster_pca`.
    """

    estimator: Any
    n_components: int
    feature_names: tuple[str, ...]
    explained_variance_ratio: np.ndarray
    cumulative_variance_ratio: np.ndarray
    components: np.ndarray
    n_samples_fit: int
    raster: RasterData | None = None
    out_path: Path | None = None
    explained_variance: np.ndarray | None = None

    @property
    def band_names(self) -> tuple[str, ...]:
        """Input raster band names (alias for :attr:`feature_names`)."""
        return self.feature_names

    @property
    def explained_variance_percent(self) -> np.ndarray:
        """Percentage of total variance explained by each component (0–100)."""
        return np.asarray(self.explained_variance_ratio, dtype=np.float64) * 100.0

    @property
    def cumulative_variance_percent(self) -> np.ndarray:
        """Cumulative percentage of variance explained (0–100)."""
        return np.asarray(self.cumulative_variance_ratio, dtype=np.float64) * 100.0

    def _get_explained_variance(self) -> np.ndarray:
        """Return 1D ``float64`` explained variance array or raise ``ValueError``."""
        if self.explained_variance is not None:
            return np.asarray(self.explained_variance, dtype=np.float64)
        fitted = (
            self.estimator.named_steps.get("pca")
            if isinstance(self.estimator, Pipeline)
            else self.estimator
        )
        ev = getattr(fitted, "explained_variance_", None)
        if ev is not None:
            return np.asarray(ev, dtype=np.float64)
        msg = (
            "explained_variance is not available on this PCAResult; "
            "cannot compute loadings."
        )
        raise ValueError(msg)

    @property
    def loadings(self) -> np.ndarray:
        """Component loadings of shape ``(n_components, n_bands)``.

        Computed as ``components * sqrt(explained_variance)[:, None]``.
        Represents band–component **correlation loadings** when fitted with
        ``standardize=True`` and **covariance loadings** when
        ``standardize=False``.
        """
        ev = np.maximum(self._get_explained_variance(), 0.0)
        return np.asarray(self.components, dtype=np.float64) * np.sqrt(ev)[:, None]

    def summary(self) -> str:
        """Return a formatted multi-line variance summary for all components."""
        lines = [
            f"PCAResult (n_components={self.n_components}, "
            f"n_samples_fit={self.n_samples_fit})",
            f"  {'Component':<10s} {'Variance (%)':>14s} {'Cumulative (%)':>16s}",
        ]
        for idx in range(self.n_components):
            var_pct = float(self.explained_variance_ratio[idx]) * 100.0
            cum_pct = float(self.cumulative_variance_ratio[idx]) * 100.0
            lines.append(f"  {f'PC{idx + 1}':<10s} {var_pct:14.2f} {cum_pct:16.2f}")
        total_pct = (
            float(self.cumulative_variance_ratio[-1]) * 100.0
            if self.n_components > 0
            else 0.0
        )
        lines.append(f"Total variance explained: {total_pct:.2f}%")
        return "\n".join(lines)

    def loadings_to_dict(self) -> dict[str, dict[str, float]]:
        """Return component loadings as nested ``{pc_name: {band: loading}}``."""
        load_mat = self.loadings
        return {
            f"PC{i + 1}": {
                name: float(load_mat[i, j]) for j, name in enumerate(self.feature_names)
            }
            for i in range(self.n_components)
        }

    def loadings_dataframe(self) -> Any:
        """Return component loadings as a ``pandas.DataFrame``.

        Rows correspond to :attr:`band_names` and columns to ``PC1..PCk``.
        Requires optional ``pandas`` to be installed.
        """
        try:
            import pandas as pd
        except ImportError as exc:
            msg = (
                "pandas is required for loadings_dataframe(). "
                "Install it with: pip install pandas"
            )
            raise ImportError(msg) from exc
        columns = [f"PC{i + 1}" for i in range(self.n_components)]
        return pd.DataFrame(
            self.loadings.T,
            index=list(self.feature_names),
            columns=columns,
        )

    def to_markdown(self, *, top_n: int = 5) -> str:
        """Return a Markdown table of variance explained and top band loadings.

        Parameters
        ----------
        top_n : int, optional
            Maximum number of bands (sorted by absolute loading) shown per
            component, by default ``5``.

        Returns
        -------
        str
            Formatted Markdown table.
        """
        if isinstance(top_n, bool) or top_n < 1:
            msg = f"top_n must be an integer >= 1, got {top_n!r}."
            raise ValueError(msg)
        load_mat = self.loadings
        var_pct = self.explained_variance_percent
        cum_pct = self.cumulative_variance_percent
        lines = [
            "| Component | Variance (%) | Cumulative (%) | Top Loadings |",
            "| --- | ---: | ---: | --- |",
        ]
        limit = min(int(top_n), len(self.feature_names))
        for i in range(self.n_components):
            order = np.argsort(-np.abs(load_mat[i]))[:limit]
            top_items = ", ".join(
                f"{self.feature_names[j]} ({load_mat[i, j]:+.3f})" for j in order
            )
            lines.append(
                f"| PC{i + 1} | {var_pct[i]:.2f} | {cum_pct[i]:.2f} | {top_items} |"
            )
        return "\n".join(lines)


def _window_valid_mask(
    block: np.ndarray,
    src_nodata: int | float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return raw 3D block array and 2D boolean valid-pixel mask across all bands."""
    if isinstance(block, np.ma.MaskedArray):
        masked_any = np.any(np.ma.getmaskarray(block), axis=0)
        raw = np.asarray(block.data)
    else:
        raw = np.asarray(block)
        masked_any = np.zeros(raw.shape[1:], dtype=bool)

    valid = ~masked_any
    if np.issubdtype(raw.dtype, np.floating):
        valid &= np.all(np.isfinite(raw), axis=0)

    if src_nodata is not None and not (
        isinstance(src_nodata, (float, np.floating)) and math.isnan(float(src_nodata))
    ):
        valid &= ~np.any(raw == src_nodata, axis=0)

    return raw, valid


def _resolve_feature_names(
    descriptions: tuple[str | None, ...],
    count: int,
) -> tuple[str, ...]:
    """Derive feature names from descriptions or fallback to ``band_1..N``."""
    if len(descriptions) == count and all(
        isinstance(desc, str) and len(desc.strip()) > 0 for desc in descriptions
    ):
        return tuple(str(desc) for desc in descriptions)
    return tuple(f"band_{idx}" for idx in range(1, count + 1))


def _allocate_proportional_quotas(
    valid_counts: list[int],
    target_samples: int,
) -> list[int]:
    """Allocate proportional per-window quotas summing to ``target_samples``."""
    counts = np.asarray(valid_counts, dtype=np.int64)
    total = int(counts.sum())
    if target_samples >= total:
        return counts.tolist()

    exact = counts * (float(target_samples) / float(total))
    quotas = np.minimum(np.floor(exact).astype(np.int64), counts)
    remainder = int(target_samples - int(quotas.sum()))

    if remainder > 0:
        frac = exact - quotas
        eligible = np.flatnonzero(quotas < counts)
        order = eligible[np.argsort(-frac[eligible], kind="mergesort")]
        quotas[order[:remainder]] += 1

    return quotas.tolist()


def _convert_to_cog(
    src_tif: Path,
    dst_cog: Path,
    *,
    compress: str | None,
    blocksize: int = 512,
) -> None:
    """Convert an on-disk GeoTIFF to a Cloud-Optimized GeoTIFF."""
    cog_options: dict[str, Any] = {
        "BLOCKSIZE": blocksize,
        "OVERVIEW_RESAMPLING": "NEAREST",
        "BIGTIFF": "IF_SAFER",
    }
    if compress is not None:
        cog_options["COMPRESS"] = compress
    rasterio.shutil.copy(src_tif, dst_cog, driver="COG", **cog_options)


def raster_pca(
    raster: RasterInput,
    n_components: int | float | None = None,
    *,
    standardize: bool = True,
    n_samples: int = 10_000,
    block_size: int = 512,
    nodata: float | None = -9999.0,
    out_path: str | Path | None = None,
    compress: str | None = "DEFLATE",
    cog: bool = False,
    overwrite: bool = True,
    random_state: int | None = 42,
) -> PCAResult:
    """Compute Principal Component Analysis (PCA) over a raster in memory-safe windows.

    Samples up to ``n_samples`` valid pixels proportionally across spatial
    windows, fits ``sklearn.decomposition.PCA`` (optionally preceded by
    ``StandardScaler``), and transforms the full scene block-by-block.

    Parameters
    ----------
    raster : str | Path | RasterData
        Multi-band input raster (must have at least 2 bands). Streamed per
        window when given a file path.
    n_components : int | float | None, optional
        Number of components (``1 <= int <= n_bands``), target cumulative
        variance ratio (``0.0 < float < 1.0``), or ``None`` to keep all bands.
    standardize : bool, optional
        If ``True``, wraps PCA in ``Pipeline([("scaler", StandardScaler()),
        ("pca", PCA(...))])`` (correlation-matrix PCA), by default ``True``.
    n_samples : int, optional
        Maximum valid pixels sampled across the raster to fit PCA (``>= 2``),
        by default ``10_000``.
    block_size : int, optional
        Window tile size in pixels (``>= 1``), by default ``512``.
    nodata : float | None, optional
        Output NoData value for ``float32`` PC bands (``np.nan`` if ``None``),
        by default ``-9999.0``.
    out_path : str | Path | None, optional
        If provided, streams PC bands directly to disk (and sets
        ``result.raster = None``). Otherwise returns an in-memory
        :class:`RasterData` in ``result.raster``.
    compress : str | None, optional
        Compression codec when writing ``out_path``, by default ``"DEFLATE"``.
    cog : bool, optional
        If ``True`` and ``out_path`` is provided, converts output to a
        Cloud-Optimized GeoTIFF on disk, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.
    random_state : int | None, optional
        Random seed for deterministic sampling and PCA solver, by default ``42``.

    Returns
    -------
    PCAResult
        Fitted PCA estimator, explained variance ratios, loadings, and output
        PC raster or file path.
    """
    if isinstance(n_samples, bool) or n_samples < 2:
        msg = f"n_samples must be an integer >= 2, got {n_samples!r}."
        raise ValueError(msg)
    if isinstance(block_size, bool) or block_size < 1:
        msg = f"block_size must be an integer >= 1, got {block_size!r}."
        raise ValueError(msg)
    if isinstance(n_components, bool):
        msg = "n_components must be an int, float in (0, 1), or None, not bool."
        raise ValueError(msg)
    if n_components is not None and not isinstance(n_components, (int, float)):
        msg = (
            "n_components must be an int, float in (0, 1), or None, "
            f"got {type(n_components).__name__}."
        )
        raise TypeError(msg)

    out_target = Path(out_path) if out_path is not None else None
    if out_target is not None and not overwrite and out_target.exists():
        msg = f"Destination file already exists and overwrite=False: {out_target}"
        raise FileExistsError(msg)

    effective_nodata = float("nan") if nodata is None else float(nodata)
    nodata_f32 = np.float32(effective_nodata)

    with contextlib.ExitStack() as stack:
        src_ds: Any | None = None
        src_mem: RasterData | None = None
        if isinstance(raster, RasterData):
            src_mem = raster
            count = raster.count
            height = raster.height
            width = raster.width
            crs = raster.crs
            transform = raster.transform
            src_nodata = raster.nodata
            descriptions = raster.descriptions
        elif isinstance(raster, (str, Path)):
            src_ds = stack.enter_context(rasterio.open(raster))
            count = int(src_ds.count)
            height = int(src_ds.height)
            width = int(src_ds.width)
            crs = src_ds.crs
            transform = src_ds.transform
            src_nodata = src_ds.nodata
            descriptions = tuple(src_ds.descriptions)
        else:
            msg = f"Expected str, Path, or RasterData, got {type(raster).__name__}."
            raise TypeError(msg)

        if count < 2:
            msg = f"PCA requires at least 2 input bands, got {count} band."
            raise ValueError(msg)

        if isinstance(n_components, int):
            if n_components < 1 or n_components > count:
                msg = (
                    f"Integer n_components must be in [1, {count}], got {n_components}."
                )
                raise ValueError(msg)
        elif isinstance(n_components, float) and (
            not math.isfinite(n_components) or not (0.0 < n_components < 1.0)
        ):
            msg = (
                "Float n_components (variance ratio) must be strictly in "
                f"(0.0, 1.0), got {n_components!r}."
            )
            raise ValueError(msg)

        feature_names = _resolve_feature_names(descriptions, count)

        windows: list[Window] = []
        for row_off in range(0, height, block_size):
            win_h = min(block_size, height - row_off)
            for col_off in range(0, width, block_size):
                win_w = min(block_size, width - col_off)
                windows.append(Window(col_off, row_off, win_w, win_h))

        def _read_window(win: Window) -> np.ndarray:
            if src_ds is not None:
                return np.asarray(src_ds.read(window=win))
            assert src_mem is not None
            r0, c0 = int(win.row_off), int(win.col_off)
            r1, c1 = r0 + int(win.height), c0 + int(win.width)
            return src_mem.data[:, r0:r1, c0:c1]

        # Pass 1: count valid pixels per window
        valid_counts: list[int] = []
        for win in windows:
            _, vmask = _window_valid_mask(_read_window(win), src_nodata)
            valid_counts.append(int(np.count_nonzero(vmask)))

        total_valid = sum(valid_counts)
        min_required = max(2, n_components) if isinstance(n_components, int) else 2
        if total_valid < min_required:
            msg = (
                f"Found only {total_valid} valid pixels, which is fewer than the "
                f"minimum required ({min_required}) to fit PCA."
            )
            raise ValueError(msg)

        # Pass 2: spatially proportional deterministic sampling
        target_samples = min(int(n_samples), total_valid)
        if target_samples < min_required:
            msg = (
                f"Sample count ({target_samples}) is smaller than required "
                f"n_components ({min_required})."
            )
            raise ValueError(msg)

        quotas = _allocate_proportional_quotas(valid_counts, target_samples)
        rng = np.random.default_rng(random_state)

        sample_chunks: list[np.ndarray] = []
        for win, quota in zip(windows, quotas, strict=True):
            if quota <= 0:
                continue
            raw_block, vmask = _window_valid_mask(_read_window(win), src_nodata)
            x_valid = np.asarray(raw_block[:, vmask].T, dtype=np.float64)
            if quota < x_valid.shape[0]:
                chosen = rng.choice(x_valid.shape[0], size=quota, replace=False)
                x_valid = x_valid[chosen]
            sample_chunks.append(x_valid)

        x_fit = np.ascontiguousarray(np.vstack(sample_chunks), dtype=np.float64)

        pca_est = PCA(n_components=n_components, random_state=random_state)
        model: Any = (
            Pipeline([("scaler", StandardScaler()), ("pca", pca_est)])
            if standardize
            else pca_est
        )
        model.fit(x_fit)

        fitted_pca = model.named_steps["pca"] if isinstance(model, Pipeline) else model
        n_out = int(fitted_pca.n_components_)
        ev = np.asarray(fitted_pca.explained_variance_, dtype=np.float64)
        evr = np.asarray(fitted_pca.explained_variance_ratio_, dtype=np.float64)
        cum_evr = np.cumsum(evr, dtype=np.float64)
        components = np.asarray(fitted_pca.components_, dtype=np.float64)
        pc_descriptions = tuple(f"PC{i}" for i in range(1, n_out + 1))

        dst_ds: Any | None = None
        write_path: Path | None = None
        out_array: np.ndarray | None = None

        if out_target is not None:
            out_target.parent.mkdir(parents=True, exist_ok=True)
            if cog:
                tmpdir = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                write_path = tmpdir / "pca.tif"
                write_compress: str | None = None
            else:
                write_path = out_target
                write_compress = compress

            profile: dict[str, Any] = {
                "driver": "GTiff",
                "count": n_out,
                "height": height,
                "width": width,
                "dtype": "float32",
                "crs": crs,
                "transform": transform,
                "nodata": effective_nodata,
            }
            if write_compress is not None:
                profile["compress"] = write_compress

            dst_ds = stack.enter_context(rasterio.open(write_path, "w", **profile))
            for idx, desc in enumerate(pc_descriptions, start=1):
                dst_ds.set_band_description(idx, desc)
        else:
            out_array = np.full((n_out, height, width), nodata_f32, dtype=np.float32)

        for win in windows:
            raw_block, vmask = _window_valid_mask(_read_window(win), src_nodata)
            win_h, win_w = int(win.height), int(win.width)
            pc_win = np.full((n_out, win_h, win_w), nodata_f32, dtype=np.float32)

            if np.any(vmask):
                x_valid = np.ascontiguousarray(raw_block[:, vmask].T, dtype=np.float64)
                transformed = np.asarray(model.transform(x_valid), dtype=np.float32)
                pc_win[:, vmask] = transformed.T

            if dst_ds is not None:
                dst_ds.write(pc_win, window=win)
            else:
                assert out_array is not None
                r0, c0 = int(win.row_off), int(win.col_off)
                out_array[:, r0 : r0 + win_h, c0 : c0 + win_w] = pc_win

        if dst_ds is not None:
            dst_ds.close()
            if cog and write_path is not None and out_target is not None:
                _convert_to_cog(write_path, out_target, compress=compress)
            return PCAResult(
                estimator=model,
                n_components=n_out,
                feature_names=feature_names,
                explained_variance_ratio=evr,
                cumulative_variance_ratio=cum_evr,
                components=components,
                n_samples_fit=int(x_fit.shape[0]),
                raster=None,
                out_path=out_target,
                explained_variance=ev,
            )

        assert out_array is not None
        out_profile: dict[str, Any] = {
            "driver": "GTiff",
            "count": n_out,
            "height": height,
            "width": width,
            "dtype": "float32",
            "crs": crs,
            "transform": transform,
            "nodata": effective_nodata,
        }
        out_raster = RasterData(
            data=out_array,
            profile=out_profile,
            crs=crs,
            transform=transform,
            nodata=effective_nodata,
            descriptions=pc_descriptions,
        )
        return PCAResult(
            estimator=model,
            n_components=n_out,
            feature_names=feature_names,
            explained_variance_ratio=evr,
            cumulative_variance_ratio=cum_evr,
            components=components,
            n_samples_fit=int(x_fit.shape[0]),
            raster=out_raster,
            out_path=None,
            explained_variance=ev,
        )

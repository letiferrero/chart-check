"""How different are the synthetic charts from the real ones?

Both sets are turned into feature vectors by the same frozen network
(``chart_check.training.embed.Embedder``), then compared five ways:

1. **PCA**: how many directions hold 90% of the variation (explained
   variance and a scree plot), and a 2D picture of both sets.
2. **Classifier two-sample test**: a logistic regression tries to tell
   real from synthetic (5-fold cross-validation). AUC 0.5 = the two sets
   look the same to the network; AUC 1.0 = always told apart. Also per
   chart type (bar, line, pie...), since types are not equally common.
3. **MMD** (maximum mean discrepancy, RBF kernel, median-distance
   bandwidth): one distance between the two clouds of points, with a
   permutation p-value (shuffle the real/synthetic labels many times).
4. **Per-direction KS tests** on the first 10 principal components, with
   Benjamini-Hochberg correction for testing 10 times, and effect sizes
   (KS statistic and Cohen's d) so a "significant" but tiny shift is
   visible as tiny.
5. **Nearest neighbours**: among the k closest charts of each real chart,
   the share that is synthetic, against the share expected by chance.
   Far below chance = real charts sit apart from synthetic ones.

Outputs (``--out`` folder): ``distribution.json`` (every number),
``pca_2d.png``, ``scree.png``, ``distribution.html`` (interactive PCA and,
with ``--umap``, UMAP maps) and ``embeddings.npz`` (re-used on the next run).

Run::

    python -m chart_check.analysis.distribution --data-root data/arrow \
        --model siglip_base --n-real 300 --n-synthetic 300 --out runs/_analysis/distribution
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Adjusted p-values (false discovery rate) for several tests at once.

    Args:
        p_values: One raw p-value per test.

    Returns:
        Adjusted p-values in the same order (compare them with 0.05).
    """
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    # Step 1: p * n / rank, for the sorted p-values.
    scaled = p[order] * n / np.arange(1, n + 1)
    # Step 2: make them non-decreasing from the largest down, cap at 1.
    adjusted_sorted = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])
    adjusted = np.empty(n)
    adjusted[order] = adjusted_sorted
    return adjusted


def rbf_mmd2(x: np.ndarray, y: np.ndarray, bandwidth: float) -> float:
    """Unbiased squared MMD between two samples with an RBF kernel.

    Args:
        x: First sample, ``(n, d)``.
        y: Second sample, ``(m, d)``.
        bandwidth: Kernel width (same units as the distances).
    """
    z = np.vstack([x, y])
    squared = np.sum(z**2, axis=1)
    distances = np.maximum(squared[:, None] + squared[None, :] - 2 * z @ z.T, 0)
    kernel = np.exp(-distances / (2 * bandwidth**2))
    n, m = len(x), len(y)
    kxx, kyy, kxy = kernel[:n, :n], kernel[n:, n:], kernel[:n, n:]
    # Unbiased: leave out each point's similarity with itself.
    term_x = (kxx.sum() - np.trace(kxx)) / (n * (n - 1))
    term_y = (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
    return float(term_x + term_y - 2 * kxy.mean())


def chart_type_label(value: Any) -> str:
    """One readable chart type: ``["bar chart"]`` -> ``bar chart``.

    The Arrow ``chart_type`` column holds a list per chart (most have one
    type; a few have two, joined with ``+``).
    """
    if isinstance(value, str) and value.startswith("["):
        value = ast.literal_eval(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        return " + ".join(str(v) for v in value) or "unknown"
    return str(value)


@dataclass
class EmbeddedSample:
    """Vectors of one set of charts, with their chart types and keys."""

    vectors: np.ndarray
    chart_types: np.ndarray
    keys: np.ndarray


class DistributionGap:
    """Compare real and synthetic charts in a network's feature space.

    Args:
        real: Real charts' vectors.
        synthetic: Synthetic charts' vectors.
        seed: Seed of every random step (CV folds, permutations, UMAP).
        permutations: Shuffles for the MMD p-value.
        neighbours: k of the nearest-neighbour check.
    """

    def __init__(self, real: EmbeddedSample, synthetic: EmbeddedSample, seed: int = 42, permutations: int = 200,
                 neighbours: int = 10) -> None:
        if real.vectors.shape[1] != synthetic.vectors.shape[1]:
            raise ValueError("Real and synthetic vectors come from different networks")
        self.real = real
        self.synthetic = synthetic
        self.seed = seed
        self.permutations = permutations
        self.neighbours = neighbours
        # Both sets together; label 1 = synthetic.
        self.vectors = np.vstack([real.vectors, synthetic.vectors]).astype(np.float64)
        self.is_synthetic = np.r_[np.zeros(len(real.vectors)), np.ones(len(synthetic.vectors))].astype(int)
        self.chart_types = np.array([chart_type_label(v) for v in np.r_[real.chart_types, synthetic.chart_types]])
        # Standardised once: every feature gets the same weight.
        self.standardised = StandardScaler().fit_transform(self.vectors)
        self.pca = PCA(random_state=seed).fit(self.standardised)
        self.components = self.pca.transform(self.standardised)

    def pca_summary(self) -> dict[str, Any]:
        """Explained variance and how many components hold 90% of it."""
        ratio = self.pca.explained_variance_ratio_
        cumulative = np.cumsum(ratio)
        return {
            "dimension": int(self.vectors.shape[1]),
            "components_for_90pct": int(np.searchsorted(cumulative, 0.90) + 1),
            "explained_variance_ratio_top10": [round(float(r), 4) for r in ratio[:10]],
            "cumulative_top10": [round(float(c), 4) for c in cumulative[:10]],
        }

    def classifier_auc(self) -> dict[str, Any]:
        """Can a logistic regression tell real from synthetic? (5-fold CV AUC)."""
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed)
        # Each chart is scored by a model that never saw it.
        scores = cross_val_predict(model, self.vectors, self.is_synthetic, cv=folds, method="predict_proba")[:, 1]
        per_type = {}
        for chart_type in sorted(set(self.chart_types)):
            mask = self.chart_types == chart_type
            counts = np.bincount(self.is_synthetic[mask], minlength=2)
            if counts.min() >= 5:  # an AUC on fewer charts is noise
                per_type[str(chart_type)] = {"auc": round(float(roc_auc_score(self.is_synthetic[mask], scores[mask])), 4),
                                             "real": int(counts[0]), "synthetic": int(counts[1])}
        return {
            "auc": round(float(roc_auc_score(self.is_synthetic, scores)), 4),
            "reading": "0.5 = the network cannot tell them apart, 1.0 = it always can",
            "per_chart_type": per_type,
        }

    def mmd(self, max_components: int = 50) -> dict[str, Any]:
        """RBF MMD on the first principal components, with a permutation p-value."""
        k = min(max_components, self.components.shape[1])
        points = self.components[:, :k]
        # Median heuristic: the kernel width is the median distance between charts.
        sample = points[np.random.default_rng(self.seed).choice(len(points), min(len(points), 1000), replace=False)]
        diffs = np.sqrt(np.maximum(((sample[:, None, :] - sample[None, :, :]) ** 2).sum(-1), 0))
        bandwidth = float(np.median(diffs[np.triu_indices(len(sample), 1)]))
        real_points, synthetic_points = points[self.is_synthetic == 0], points[self.is_synthetic == 1]
        observed = rbf_mmd2(real_points, synthetic_points, bandwidth)
        # Permutations: how big is MMD when the labels mean nothing?
        rng = np.random.default_rng(self.seed)
        n_real = len(real_points)
        null = []
        for _ in range(self.permutations):
            order = rng.permutation(len(points))
            null.append(rbf_mmd2(points[order[:n_real]], points[order[n_real:]], bandwidth))
        p_value = (1 + sum(v >= observed for v in null)) / (1 + self.permutations)
        return {"mmd2": round(observed, 5), "p_value": round(float(p_value), 4), "bandwidth": round(bandwidth, 4),
                "components_used": k, "permutations": self.permutations,
                "null_mean": round(float(np.mean(null)), 5), "null_95th": round(float(np.percentile(null, 95)), 5)}

    def ks_per_component(self, top: int = 10) -> list[dict[str, Any]]:
        """KS test per principal component, BH-corrected, with effect sizes."""
        rows = []
        for i in range(min(top, self.components.shape[1])):
            real_values = self.components[self.is_synthetic == 0, i]
            synthetic_values = self.components[self.is_synthetic == 1, i]
            test = ks_2samp(real_values, synthetic_values)
            pooled = np.sqrt((real_values.var(ddof=1) + synthetic_values.var(ddof=1)) / 2)
            rows.append({"component": i + 1, "ks_statistic": round(float(test.statistic), 4),
                         "p_value": float(test.pvalue),
                         "cohens_d": round(float((synthetic_values.mean() - real_values.mean()) / pooled), 3)})
        adjusted = benjamini_hochberg(np.array([r["p_value"] for r in rows]))
        for row, p in zip(rows, adjusted, strict=True):
            row["p_adjusted_bh"] = float(p)
            row["different"] = bool(p < 0.05)
        return rows

    def neighbour_share(self) -> dict[str, Any]:
        """Share of synthetic charts among each real chart's k nearest neighbours."""
        k = min(self.neighbours, len(self.vectors) - 1)
        index = NearestNeighbors(n_neighbors=k + 1).fit(self.standardised)
        _, neighbours = index.kneighbors(self.standardised[self.is_synthetic == 0])
        # Column 0 is the chart itself: skip it.
        share = float(self.is_synthetic[neighbours[:, 1:]].mean())
        n_real, n_synthetic = int((self.is_synthetic == 0).sum()), int(self.is_synthetic.sum())
        chance = n_synthetic / (n_real + n_synthetic - 1)
        return {"k": k, "synthetic_share": round(share, 4), "chance": round(chance, 4),
                "ratio_to_chance": round(share / chance, 3) if chance else None}

    def report(self) -> dict[str, Any]:
        """Every measurement in one dictionary."""
        return {
            "charts": {"real": int((self.is_synthetic == 0).sum()), "synthetic": int(self.is_synthetic.sum())},
            "pca": self.pca_summary(),
            "classifier_two_sample": self.classifier_auc(),
            "mmd": self.mmd(),
            "ks_top10_components": self.ks_per_component(),
            "nearest_neighbours": self.neighbour_share(),
        }

    # Pictures -----------------------------------------------------------------

    def plots(self, out: Path, title: str, umap: bool = False) -> list[Path]:
        """PCA 2D + scree as PNG, and an interactive HTML page."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        written = []
        colours = {0: "#1f77b4", 1: "#e0533f"}
        names = {0: "real", 1: "synthetic"}
        # PCA 2D scatter.
        fig, ax = plt.subplots(figsize=(7, 6))
        for label in (1, 0):
            mask = self.is_synthetic == label
            ax.scatter(self.components[mask, 0], self.components[mask, 1], s=10, alpha=0.6, c=colours[label],
                       label=f"{names[label]} ({mask.sum()})")
        ratio = self.pca.explained_variance_ratio_
        ax.set_xlabel(f"PC1 ({100 * ratio[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({100 * ratio[1]:.1f}%)")
        ax.set_title(title)
        ax.legend(frameon=False)
        fig.tight_layout()
        written.append(out / "pca_2d.png")
        fig.savefig(written[-1], dpi=150)
        plt.close(fig)
        # Scree plot: variance per component and cumulative.
        fig, ax = plt.subplots(figsize=(7, 4))
        top = min(40, len(ratio))
        ax.bar(np.arange(1, top + 1), ratio[:top], color="#888888")
        ax2 = ax.twinx()
        ax2.plot(np.arange(1, top + 1), np.cumsum(ratio)[:top], color="#e0533f")
        ax2.axhline(0.9, color="#e0533f", lw=0.8, ls="--")
        ax.set_xlabel("principal component")
        ax.set_ylabel("share of variance")
        ax2.set_ylabel("cumulative")
        ax.set_title("Scree plot")
        fig.tight_layout()
        written.append(out / "scree.png")
        fig.savefig(written[-1], dpi=150)
        plt.close(fig)
        written.append(self._html(out / "distribution.html", title, umap))
        return written

    def _html(self, path: Path, title: str, umap: bool) -> Path:
        """Interactive PCA (and UMAP) maps with plotly, one self-contained page."""
        import plotly.express as px

        frame = pd.DataFrame({
            "PC1": self.components[:, 0], "PC2": self.components[:, 1],
            "domain": np.where(self.is_synthetic == 1, "synthetic", "real"),
            "chart_type": self.chart_types,
            "key": np.r_[self.real.keys, self.synthetic.keys],
        })
        figures = [px.scatter(frame, x="PC1", y="PC2", color="domain", hover_data=["chart_type", "key"],
                              opacity=0.6, title=f"{title}: PCA")]
        if umap:
            try:
                import umap as umap_module
            except ImportError:
                logger.warning("umap-learn is not installed: uv sync --group analysis")
            else:
                points = umap_module.UMAP(n_neighbors=15, min_dist=0.1, random_state=self.seed).fit_transform(
                    self.components[:, : min(50, self.components.shape[1])])
                frame["UMAP1"], frame["UMAP2"] = points[:, 0], points[:, 1]
                figures.append(px.scatter(frame, x="UMAP1", y="UMAP2", color="domain",
                                          hover_data=["chart_type", "key"], opacity=0.6, title=f"{title}: UMAP"))
        parts = [figure.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False)
                 for i, figure in enumerate(figures)]
        path.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title></head><body>"
                        + "".join(parts) + "</body></html>", encoding="utf-8")
        return path


# Command line --------------------------------------------------------------------


def _sample(arrow: Any, n: int, seed: int) -> Any:
    """A random sample of n charts (all when the set is smaller)."""
    if n >= len(arrow):
        return arrow
    indices = np.sort(np.random.default_rng(seed).choice(len(arrow), n, replace=False))
    return arrow.select(indices.tolist())


def _embedded(embedder: Any, arrow: Any, is_synthetic: bool) -> EmbeddedSample:
    """Vectors + chart types + keys of a sample."""
    from chart_check.training.data.sources import metadata_frame

    meta = metadata_frame(arrow, ["key", "chart_type"])
    # Plain unicode arrays (not object arrays), so np.load works without pickle.
    types = np.array([chart_type_label(v) for v in meta["chart_type"]], dtype=str)
    keys = np.array(meta["key"].astype(str).tolist(), dtype=str)
    return EmbeddedSample(embedder.embed(arrow, is_synthetic=is_synthetic), types, keys)


def main(argv: list[str] | None = None) -> int:
    """Embed a sample of real and synthetic charts and compare them."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="data/arrow")
    parser.add_argument("--model", default="siglip_base", help="cnn | efficientnet_b0 | siglip_base | siglip_so400m")
    parser.add_argument("--run", default=None, help="use a trained run's best.pt (runs/<name>)")
    parser.add_argument("--real-split", default="all", help="split of real/ (all, track2_test...)")
    parser.add_argument("--synthetic", default="synth_13855/train", help="<folder>/<split> of the synthetic charts")
    parser.add_argument("--n-real", type=int, default=300)
    parser.add_argument("--n-synthetic", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--umap", action="store_true", help="add a UMAP map to the HTML page")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="runs/_analysis/distribution")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    from datasets import load_from_disk

    from chart_check.training.config import write_json_atomic
    from chart_check.training.embed import Embedder

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if out.resolve().is_relative_to(Path("runs").resolve()):
        from chart_check.training.experiment import ignore_folder

        ignore_folder(Path("runs"))
    cache = out / "embeddings.npz"
    settings = {k: getattr(args, k) for k in ("model", "run", "real_split", "synthetic", "n_real", "n_synthetic",
                                              "seed")}
    # Step 1: vectors (re-used when the same settings were run before).
    if cache.exists() and json.loads(str(np.load(cache, allow_pickle=False)["settings"])) == settings:
        saved = np.load(cache, allow_pickle=False)
        real = EmbeddedSample(saved["real"], saved["real_types"], saved["real_keys"])
        synthetic = EmbeddedSample(saved["synthetic"], saved["synthetic_types"], saved["synthetic_keys"])
        logger.info("Re-using %s", cache)
    else:
        root = Path(args.data_root)
        folder, split = args.synthetic.split("/")
        real_arrow = _sample(load_from_disk(str(root / "real"))[args.real_split], args.n_real, args.seed)
        synthetic_arrow = _sample(load_from_disk(str(root / folder))[split], args.n_synthetic, args.seed)
        embedder = Embedder(args.model, run_dir=args.run, batch_size=args.batch_size)
        real = _embedded(embedder, real_arrow, False)
        synthetic = _embedded(embedder, synthetic_arrow, True)
        partial = out / "embeddings.part.npz"
        np.savez(partial, real=real.vectors, synthetic=synthetic.vectors, real_types=real.chart_types,
                 synthetic_types=synthetic.chart_types, real_keys=real.keys, synthetic_keys=synthetic.keys,
                 settings=json.dumps(settings))
        partial.replace(cache)
    # Step 2: the five measurements.
    gap = DistributionGap(real, synthetic, seed=args.seed, permutations=args.permutations)
    report = {"settings": settings, **gap.report()}
    write_json_atomic(out / "distribution.json", report)
    # Step 3: pictures.
    title = f"{args.model}{' (trained)' if args.run else ''}: real vs synthetic"
    files = gap.plots(out, title, umap=args.umap)
    summary = {k: report[k] for k in ("charts", "pca", "mmd", "nearest_neighbours")}
    summary["classifier_auc"] = report["classifier_two_sample"]["auc"]
    summary["ks_components_different"] = sum(r["different"] for r in report["ks_top10_components"])
    print(json.dumps(summary, indent=2))
    print("Wrote", out / "distribution.json", *files, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())

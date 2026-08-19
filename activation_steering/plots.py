"""Reusable, behavior-agnostic matplotlib plots.

Every function takes data plus an output path and writes a PNG. Nothing
here knows what the behavior is; axis labels come from the generic
framework vocabulary (projection, separation, alpha, damage).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from activation_steering.discovery import LayerValidation
from activation_steering.experiments import SweepRecord


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_projection_histogram(pos_scores, neg_scores, layer: int, path) -> Path:
    """Held-out positive vs negative projection scores at one layer."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(list(pos_scores), bins=15, alpha=0.6, label="positive")
    ax.hist(list(neg_scores), bins=15, alpha=0.6, label="negative")
    ax.set_xlabel("projection h . v")
    ax.set_ylabel("count")
    ax.set_title(f"held-out projections, layer {layer}")
    ax.legend()
    return _save(fig, path)


def plot_separation_by_layer(validation: List[LayerValidation], path) -> Path:
    layers = [v.layer for v in validation]
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(layers, [v.separation for v in validation], marker="o", label="separation")
    ax1.set_xlabel("layer (decoder block output)")
    ax1.set_ylabel("separation (mean pos - mean neg projection)")
    ax2 = ax1.twinx()
    ax2.plot(layers, [v.roc_auc for v in validation], marker="s", color="tab:orange", label="ROC AUC")
    ax2.set_ylabel("ROC AUC")
    ax2.set_ylim(0.0, 1.05)
    ax1.set_title("held-out separation across layers")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right")
    return _save(fig, path)


def plot_behavior_vs_alpha(records: List[SweepRecord], layer: int, path) -> Path:
    recs = sorted((r for r in records if r.layer == layer), key=lambda r: r.alpha)
    if not recs:
        raise ValueError(f"no sweep records for layer {layer}")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r.alpha for r in recs], [r.behavior_score for r in recs], marker="o", label="steered")
    ax.axhline(recs[0].baseline_score, linestyle="--", color="gray", label="baseline")
    ax.set_xlabel("alpha")
    ax.set_ylabel("behavior score")
    ax.set_title(f"behavior vs alpha, layer {layer} ({recs[0].mode})")
    ax.legend()
    return _save(fig, path)


def plot_layer_alpha_heatmap(records: List[SweepRecord], path, value: str = "objective") -> Path:
    """Matrix of layer x alpha for any SweepRecord scalar field."""
    layers = sorted({r.layer for r in records})
    alphas = sorted({r.alpha for r in records})
    grid = [[float("nan")] * len(alphas) for _ in layers]
    for r in records:
        grid[layers.index(r.layer)][alphas.index(r.alpha)] = getattr(r, value)
    fig, ax = plt.subplots(figsize=(1.2 + 0.8 * len(alphas), 1.0 + 0.45 * len(layers)))
    im = ax.imshow(grid, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(alphas)), [f"{a:g}" for a in alphas])
    ax.set_yticks(range(len(layers)), [str(l) for l in layers])
    ax.set_xlabel("alpha")
    ax.set_ylabel("layer")
    ax.set_title(f"{value} across layer x alpha")
    fig.colorbar(im, ax=ax)
    return _save(fig, path)


def plot_tradeoff(records: List[SweepRecord], path) -> Path:
    """Behavior improvement vs collateral damage; ideal points sit top-left."""
    fig, ax = plt.subplots(figsize=(6, 4))
    sc = ax.scatter(
        [r.damage for r in records],
        [r.behavior_improvement for r in records],
        c=[r.layer for r in records],
        cmap="viridis",
    )
    for r in records:
        ax.annotate(f"L{r.layer}/a{r.alpha:g}", (r.damage, r.behavior_improvement), fontsize=6, alpha=0.7)
    ax.set_xlabel("collateral damage score")
    ax.set_ylabel("behavior improvement")
    ax.set_title("behavior change vs collateral damage")
    fig.colorbar(sc, ax=ax, label="layer")
    return _save(fig, path)

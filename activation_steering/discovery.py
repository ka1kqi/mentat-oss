"""Discovering and validating candidate behavior directions.

For each layer l:

    v_l = (mu_positive[l] - mu_negative[l]) / ||mu_positive[l] - mu_negative[l]||

v_l is only a CANDIDATE linear direction associated with the labeled
contrast. It is the direction along which the class means differ most,
nothing stronger:

  * it does not uniquely represent the behavior,
  * it may encode any information correlated with the labels in this
    particular dataset (topic, register, length, ...),
  * the behavior may be distributed or nonlinear, in which case a single
    direction is at best a partial handle.

Validation on held-out pairs (projection separation, AUC, ...) measures
CORRELATION only. Causal evidence requires the intervention experiments
in experiments.py.
"""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import torch


@dataclass
class LayerValidation:
    layer: int
    mean_positive: float
    mean_negative: float
    separation: float          # mean_positive - mean_negative
    effect_size: float         # Cohen's d with pooled std
    accuracy: float            # threshold at midpoint of the two means
    roc_auc: float
    probe_accuracy: Optional[float] = None  # optional logistic-regression probe


@dataclass
class SteeringVectorSet:
    """Per-layer candidate directions plus everything needed to reuse them safely.

    directions[l] is unit-norm; diff_norms[l] is the raw magnitude
    ||mu_positive - mu_negative|| at layer l. The raw magnitude matters for
    additive steering: residual-stream norms grow with depth, so adding a
    unit vector with alpha ~ 1 is usually negligible. diff_norm is the
    natural per-layer scale for `h + alpha * diff_norm * v`.
    """

    directions: torch.Tensor        # [n_layers, hidden_size], each row unit-norm
    diff_norms: torch.Tensor        # [n_layers]
    model_name: str
    hidden_size: int
    num_layers: int
    pooling: str
    metadata: dict = field(default_factory=dict)
    validation: List[LayerValidation] = field(default_factory=list)

    def vector(self, layer: int) -> torch.Tensor:
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"layer {layer} out of range [0, {self.num_layers})")
        return self.directions[layer]

    def diff_norm(self, layer: int) -> float:
        return float(self.diff_norms[layer])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        payload = {
            "format": "activation_steering.SteeringVectorSet.v1",
            "directions": self.directions,
            "diff_norms": self.diff_norms,
            "model_name": self.model_name,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "pooling": self.pooling,
            "metadata": {**self.metadata, "saved_at": datetime.datetime.now().isoformat()},
            "validation": [vars(v) for v in self.validation],
        }
        torch.save(payload, path)
        # Human-readable sidecar with everything except the tensors.
        sidecar = {k: v for k, v in payload.items() if k not in ("directions", "diff_norms")}
        Path(str(path) + ".json").write_text(json.dumps(sidecar, indent=2))

    @classmethod
    def load(cls, path: str | Path, expect_model: Optional[str] = None) -> "SteeringVectorSet":
        """Load a saved vector set.

        If expect_model is given, refuse to load vectors discovered on a
        different model. A vector is only meaningful in the activation
        space it was discovered in; silently reusing it elsewhere is the
        failure mode this check exists to prevent.
        """
        payload = torch.load(Path(path), weights_only=False)
        if payload.get("format") != "activation_steering.SteeringVectorSet.v1":
            raise ValueError(f"{path}: not a SteeringVectorSet file")
        vs = cls(
            directions=payload["directions"],
            diff_norms=payload["diff_norms"],
            model_name=payload["model_name"],
            hidden_size=payload["hidden_size"],
            num_layers=payload["num_layers"],
            pooling=payload["pooling"],
            metadata=payload["metadata"],
            validation=[LayerValidation(**v) for v in payload["validation"]],
        )
        if expect_model is not None and expect_model != vs.model_name:
            raise ValueError(
                f"vector set was discovered on model {vs.model_name!r} but is being "
                f"loaded for {expect_model!r}. Re-discover on the target model instead "
                "of reusing vectors across models."
            )
        return vs

    def check_compatible(self, wrapper) -> None:
        if wrapper.model_name != self.model_name:
            raise ValueError(
                f"vector set is for model {self.model_name!r}, wrapper is {wrapper.model_name!r}"
            )
        if wrapper.hidden_size != self.hidden_size or wrapper.num_layers != self.num_layers:
            raise ValueError(
                f"vector set shape (layers={self.num_layers}, hidden={self.hidden_size}) does not "
                f"match model (layers={wrapper.num_layers}, hidden={wrapper.hidden_size})"
            )


def discover_directions(
    pos_acts: torch.Tensor,
    neg_acts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-layer difference-of-means directions.

    Args:
        pos_acts, neg_acts: [n_examples, n_layers, hidden] pooled activations.

    Returns:
        (directions [n_layers, hidden] unit-norm, diff_norms [n_layers]).
    """
    if pos_acts.ndim != 3 or neg_acts.ndim != 3:
        raise ValueError("expected activations of shape [n, n_layers, hidden]")
    if pos_acts.shape[1:] != neg_acts.shape[1:]:
        raise ValueError(f"shape mismatch: {pos_acts.shape} vs {neg_acts.shape}")

    mu_pos = pos_acts.mean(dim=0)   # [n_layers, hidden]
    mu_neg = neg_acts.mean(dim=0)
    diff = mu_pos - mu_neg
    norms = diff.norm(dim=-1)       # [n_layers]
    if (norms == 0).any():
        raise ValueError("zero difference-of-means at some layer; positive and negative sets are identical?")
    directions = diff / norms.unsqueeze(-1)
    return directions, norms


def roc_auc(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> float:
    """Mann-Whitney AUC: P(pos > neg) + 0.5 * P(pos == neg). O(n^2), fine for small n."""
    p = pos_scores.reshape(-1, 1)
    n = neg_scores.reshape(1, -1)
    wins = (p > n).float().sum() + 0.5 * (p == n).float().sum()
    return float(wins / (p.numel() * n.numel()))


def validate_directions(
    directions: torch.Tensor,
    pos_val_acts: torch.Tensor,
    neg_val_acts: torch.Tensor,
    run_probe: bool = False,
) -> List[LayerValidation]:
    """Score candidate directions on HELD-OUT activations.

    For each layer we project held-out activations onto v_l and report
    how well the projection separates positives from negatives. This is
    correlational evidence only.

    run_probe additionally fits a logistic-regression probe on the raw
    held-out activations (requires scikit-learn). Note the probe is fit
    and evaluated on the same held-out set via cross-validation-free
    train/test split, so with few examples it is noisy and can overfit;
    treat it as a rough upper bound on linear decodability.
    """
    results = []
    n_layers = directions.shape[0]
    for l in range(n_layers):
        v = directions[l]
        pos_proj = pos_val_acts[:, l, :] @ v
        neg_proj = neg_val_acts[:, l, :] @ v

        mp, mn = float(pos_proj.mean()), float(neg_proj.mean())
        sp, sn = float(pos_proj.std(unbiased=True)), float(neg_proj.std(unbiased=True))
        n_p, n_n = pos_proj.numel(), neg_proj.numel()
        pooled_var = ((n_p - 1) * sp**2 + (n_n - 1) * sn**2) / max(n_p + n_n - 2, 1)
        pooled_std = pooled_var ** 0.5
        effect = (mp - mn) / pooled_std if pooled_std > 0 else float("inf")

        threshold = (mp + mn) / 2
        acc = 0.5 * (float((pos_proj > threshold).float().mean()) + float((neg_proj <= threshold).float().mean()))

        probe_acc = None
        if run_probe:
            probe_acc = _probe_accuracy(pos_val_acts[:, l, :], neg_val_acts[:, l, :])

        results.append(
            LayerValidation(
                layer=l,
                mean_positive=mp,
                mean_negative=mn,
                separation=mp - mn,
                effect_size=effect,
                accuracy=acc,
                roc_auc=roc_auc(pos_proj, neg_proj),
                probe_accuracy=probe_acc,
            )
        )
    return results


def _probe_accuracy(pos: torch.Tensor, neg: torch.Tensor) -> float:
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score
    except ImportError as e:
        raise ImportError(
            "the optional logistic-regression probe requires scikit-learn: pip install scikit-learn"
        ) from e
    import numpy as np

    X = torch.cat([pos, neg]).numpy()
    y = np.array([1] * pos.shape[0] + [0] * neg.shape[0])
    n_splits = min(3, pos.shape[0], neg.shape[0])
    if n_splits < 2:
        return float("nan")
    scores = cross_val_score(LogisticRegression(max_iter=2000), X, y, cv=n_splits)
    return float(scores.mean())

"""Contrastive dataset loading and splitting.

A dataset is a list of pairs:

    {"positive": "...", "negative": "..."}

The meaning of "positive" and "negative" is entirely user-defined:
"positive" means "exhibits the target behavior", nothing more. It does
not imply desirable, and "negative" does not imply undesirable.

Pairs should ideally be semantically matched so that the dominant
difference between the two texts is the target behavior itself;
otherwise the discovered direction will absorb whatever else covaries
with the labels (topic, length, register, ...).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple


@dataclass
class ContrastPair:
    positive: str
    negative: str
    meta: dict = field(default_factory=dict)


def load_contrast_dataset(path: str | Path) -> List[ContrastPair]:
    """Load contrast pairs from a .json (list of objects) or .jsonl file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"dataset not found: {path}")

    if path.suffix == ".jsonl":
        records = []
        with path.open() as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{line_no}: invalid JSON: {e}") from e
    else:
        with path.open() as f:
            records = json.load(f)
        if not isinstance(records, list):
            raise ValueError(f"{path}: expected a JSON list of objects")

    pairs = []
    for i, rec in enumerate(records):
        if not isinstance(rec, dict) or "positive" not in rec or "negative" not in rec:
            raise ValueError(
                f"{path}: record {i} must be an object with 'positive' and 'negative' keys, got: {rec!r}"
            )
        meta = {k: v for k, v in rec.items() if k not in ("positive", "negative")}
        pairs.append(ContrastPair(positive=str(rec["positive"]), negative=str(rec["negative"]), meta=meta))

    if len(pairs) == 0:
        raise ValueError(f"{path}: dataset is empty")
    return pairs


def split_pairs(
    pairs: List[ContrastPair],
    val_fraction: float = 0.25,
    seed: int = 0,
) -> Tuple[List[ContrastPair], List[ContrastPair]]:
    """Split pairs into (discovery, validation) sets.

    The split is at the pair level, so both texts of a pair always land in
    the same split. Only the discovery split may be used to construct v;
    validation examples are held out for measuring separation.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    rng = random.Random(seed)
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    n_val = max(1, round(len(shuffled) * val_fraction))
    if n_val >= len(shuffled):
        raise ValueError(
            f"dataset too small to split: {len(pairs)} pairs with val_fraction={val_fraction}"
        )
    return shuffled[n_val:], shuffled[:n_val]


def shuffle_pair_labels(pairs: List[ContrastPair], seed: int = 0) -> List[ContrastPair]:
    """Randomly swap positive/negative within each pair (50% chance per pair).

    Used as a sanity-check control: a direction discovered from
    label-shuffled data should perform markedly worse than the real one.
    If it does not, the "signal" is probably an artifact.
    """
    rng = random.Random(seed)
    out = []
    for p in pairs:
        if rng.random() < 0.5:
            out.append(ContrastPair(positive=p.negative, negative=p.positive, meta=dict(p.meta)))
        else:
            out.append(ContrastPair(positive=p.positive, negative=p.negative, meta=dict(p.meta)))
    return out

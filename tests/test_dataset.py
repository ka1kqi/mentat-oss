import json

import pytest

from activation_steering.dataset import (
    ContrastPair,
    load_contrast_dataset,
    shuffle_pair_labels,
    split_pairs,
)


def _pairs(n):
    return [ContrastPair(positive=f"pos {i}", negative=f"neg {i}") for i in range(n)]


def test_load_json(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps([{"positive": "a", "negative": "b", "note": "x"}]))
    pairs = load_contrast_dataset(p)
    assert len(pairs) == 1
    assert pairs[0].positive == "a" and pairs[0].negative == "b"
    assert pairs[0].meta == {"note": "x"}


def test_load_jsonl(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text('{"positive": "a", "negative": "b"}\n\n{"positive": "c", "negative": "d"}\n')
    pairs = load_contrast_dataset(p)
    assert [pp.positive for pp in pairs] == ["a", "c"]


def test_load_rejects_missing_keys(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps([{"positive": "a"}]))
    with pytest.raises(ValueError, match="'positive' and 'negative'"):
        load_contrast_dataset(p)


def test_split_is_disjoint_and_deterministic():
    pairs = _pairs(20)
    d1, v1 = split_pairs(pairs, val_fraction=0.25, seed=7)
    d2, v2 = split_pairs(pairs, val_fraction=0.25, seed=7)
    assert len(v1) == 5 and len(d1) == 15
    assert [p.positive for p in d1] == [p.positive for p in d2]
    ids_d = {p.positive for p in d1}
    ids_v = {p.positive for p in v1}
    assert not ids_d & ids_v


def test_split_too_small():
    with pytest.raises(ValueError):
        split_pairs(_pairs(1), val_fraction=0.5)


def test_shuffle_labels_swaps_some_pairs():
    pairs = _pairs(50)
    shuffled = shuffle_pair_labels(pairs, seed=1)
    swapped = sum(1 for a, b in zip(pairs, shuffled) if a.positive == b.negative)
    assert 10 < swapped < 40  # ~50% with seed margin
    # texts preserved, only roles change
    for a, b in zip(pairs, shuffled):
        assert {a.positive, a.negative} == {b.positive, b.negative}

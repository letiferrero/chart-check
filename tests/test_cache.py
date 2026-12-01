import numpy as np
import pytest

from chart_check.cache import (
    _extract_record_targets,
    _synthetic_records,
    build_split_cache,
    load_cached_split,
)
from chart_check.preprocessing import ISSUE_LABELS


def test_extract_record_targets_reads_misleader_and_validates_unknown():
    valid_label = ISSUE_LABELS[0]
    y_cat, y_bin = _extract_record_targets({"misleader": [valid_label]})

    assert y_bin == 1.0
    assert y_cat[0] == 1.0
    assert np.sum(y_cat) == 1.0

    with pytest.raises(ValueError):
        _extract_record_targets({"misleader": ["nonexistent_issue_label"]})


def test_synthetic_records_raises_on_missing_or_train_small_fallback():
    dataset = {
        "train": [{"misleader": [], "image": np.zeros((16, 16, 3), dtype=np.uint8)}],
        "val": [{"misleader": [], "image": np.zeros((16, 16, 3), dtype=np.uint8)}],
    }

    with pytest.raises(KeyError):
        _synthetic_records(dataset, "train_small")

    with pytest.raises(KeyError):
        _synthetic_records(dataset, "unknown_split")


def test_build_split_cache_respects_max_samples_and_target_values(tmp_path):
    first_label = ISSUE_LABELS[0]
    second_label = ISSUE_LABELS[1] if len(ISSUE_LABELS) > 1 else ISSUE_LABELS[0]

    records = [
        {"misleader": [first_label], "image": np.full((20, 20, 3), 10, dtype=np.uint8)},
        {"misleader": [second_label], "image": np.full((20, 20, 3), 20, dtype=np.uint8)},
        {"misleader": [], "image": np.full((20, 20, 3), 30, dtype=np.uint8)},
    ]

    cache_dir = build_split_cache(
        records=records,
        output_dir=tmp_path / "cache_out",
        img_size=(16, 16),
        max_samples=2,
        chunk_size=1,
    )
    x_cache, y_cat, y_bin, _ = load_cached_split(cache_dir, mmap_images=False)

    assert x_cache.shape == (2, 16, 16, 3)
    assert y_cat.shape == (2, len(ISSUE_LABELS))
    assert y_bin.shape == (2,)
    assert y_cat[0, 0] == 1.0
    assert y_bin[0] == 1.0
    if len(ISSUE_LABELS) > 1:
        assert y_cat[1, 1] == 1.0
        assert y_bin[1] == 1.0

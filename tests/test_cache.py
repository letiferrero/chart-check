import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from chart_check.cache import (
    _extract_record_targets,
    _records_signature,
    _synthetic_records,
    build_split_cache,
    load_cached_split,
)
from chart_check.preprocessing import ISSUE_LABELS
from scripts.prepare_cache import _real_records


def test_extract_record_targets_reads_misleader_and_validates_unknown():
    valid_label = ISSUE_LABELS[0]
    y_cat, y_bin = _extract_record_targets({"misleader": [valid_label]})

    assert y_bin == 1.0
    assert y_cat[0] == 1.0
    assert np.sum(y_cat) == 1.0

    y_empty_cat, y_empty_bin = _extract_record_targets({"misleader": []})
    assert y_empty_bin == 0.0
    assert np.sum(y_empty_cat) == 0.0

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
    x_cache, y_cat, y_bin, meta = load_cached_split(cache_dir, mmap_images=False)

    assert meta["status"] == "complete"
    assert x_cache.shape == (2, 16, 16, 3)
    assert y_cat.shape == (2, len(ISSUE_LABELS))
    assert y_bin.shape == (2,)
    assert y_cat[0, 0] == 1.0
    assert y_bin[0] == 1.0
    if len(ISSUE_LABELS) > 1:
        assert y_cat[1, 1] == 1.0
        assert y_bin[1] == 1.0


def test_prepare_cache_cli_end_to_end(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "prepare_cache.py"

    synth_dir = tmp_path / "synthetic"
    imgs_dir = synth_dir / "images"
    imgs_dir.mkdir(parents=True, exist_ok=True)

    img_a = imgs_dir / "chart_a.png"
    img_b = imgs_dir / "chart_b.png"
    img_c = imgs_dir / "chart_c.png"
    Image.fromarray(np.full((24, 24, 3), 50, dtype=np.uint8)).save(img_a)
    Image.fromarray(np.full((24, 24, 3), 120, dtype=np.uint8)).save(img_b)
    Image.fromarray(np.full((24, 24, 3), 210, dtype=np.uint8)).save(img_c)

    first_label = ISSUE_LABELS[0]
    synth_df = pd.DataFrame(
        [
            {"id": "1", "split": "train", "image_path": "images/chart_a.png", "misleader": [first_label]},
            {"id": "2", "split": "train", "image_path": "images/chart_b.png", "misleader": []},
            {"id": "3", "split": "train", "image_path": "images/chart_c.png", "misleader": []},
        ]
    )

    sitecustomize = tmp_path / "sitecustomize.py"
    fixture_pickle = tmp_path / "synth_df.pkl"
    synth_df.to_pickle(fixture_pickle)
    sitecustomize.write_text(
        "import pandas as pd\n"
        "import chart_check.data as data_mod\n"
        f"df = pd.read_pickle({str(fixture_pickle)!r})\n"
        "data_mod.load_data = lambda _root: (df, {})\n",
        encoding="utf-8",
    )

    cache_root = tmp_path / "cache"
    env = dict(**os.environ)
    env["PYTHONPATH"] = f"{tmp_path}:{repo_root / 'src'}"

    bad_proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--domain",
            "synthetic",
            "--split",
            "train_small",
            "--data-root",
            str(tmp_path),
            "--cache-root",
            str(cache_root),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert bad_proc.returncode != 0

    cmd = [
        sys.executable,
        str(script_path),
        "--domain",
        "synthetic",
        "--split",
        "train",
        "--data-root",
        str(tmp_path),
        "--cache-root",
        str(cache_root),
        "--img-size",
        "16",
        "16",
        "--max-samples",
        "2",
    ]
    first_proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    assert first_proc.returncode == 0

    split_dir = cache_root / "synthetic" / "train" / "16x16"
    x_cache, y_cat, y_bin, meta = load_cached_split(split_dir, mmap_images=False)
    assert meta["status"] == "complete"
    assert x_cache.shape == (2, 16, 16, 3)
    assert y_bin.tolist() == [1.0, 0.0]
    assert y_cat[0, 0] == 1.0
    assert np.sum(y_cat[1]) == 0.0

    meta_before = json.loads((split_dir / "meta.json").read_text(encoding="utf-8"))
    second_proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    assert second_proc.returncode == 0
    meta_after = json.loads((split_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta_before == meta_after


def test_load_cached_split_rejects_failed_rebuild_with_in_progress_meta(tmp_path):
    valid_label = ISSUE_LABELS[0]
    out_dir = tmp_path / "split_cache"
    initial_records = [
        {"misleader": [valid_label], "image": np.full((16, 16, 3), 77, dtype=np.uint8)},
    ]
    build_split_cache(
        records=initial_records,
        output_dir=out_dir,
        img_size=(16, 16),
    )
    _, initial_y_cat, _, _ = load_cached_split(out_dir, mmap_images=False)
    assert initial_y_cat[0, 0] == 1.0

    # Rebuild fails mid-way on an unknown label after overwriting images.npy and setting in_progress.
    broken_records = [
        {"misleader": ["invalid_label_that_breaks"], "image": np.full((16, 16, 3), 99, dtype=np.uint8)},
    ]
    with pytest.raises(ValueError):
        build_split_cache(
            records=broken_records,
            output_dir=out_dir,
            img_size=(16, 16),
            overwrite=True,
        )

    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "in_progress"

    with pytest.raises(ValueError, match="incomplete cache"):
        load_cached_split(out_dir, mmap_images=False)


def test_real_records_applies_max_samples_before_decoding():
    decoded_indices: list[int] = []

    class FakeSplitDataset:
        def __init__(self, rows):
            self._rows = rows

        def __len__(self):
            return len(self._rows)

        def select(self, indices):
            return FakeSplitDataset([self._rows[i] for i in indices])

        def __iter__(self):
            for idx, r in enumerate(self._rows):
                decoded_indices.append(idx)
                yield r

    rows = [
        {"original_index": 0, "misleader": [], "image": "row0"},
        {"original_index": 1, "misleader": [], "image": "row1"},
        {"original_index": 2, "misleader": [], "image": "row2"},
        {"original_index": 3, "misleader": [], "image": "row3"},
    ]
    ds = {"train": FakeSplitDataset(rows)}

    selected = _real_records(ds, split="train", max_samples=2)
    assert len(selected) == 2
    assert [r["original_index"] for r in selected] == [0, 1]
    assert decoded_indices == [0, 1]


def test_records_signature_includes_real_original_index_and_context():
    rec_a = {"original_index": 10, "misleader": [], "source_domain": "real", "split": "val"}
    rec_b = {"original_index": 99, "misleader": [], "source_domain": "real", "split": "val"}

    sig_a = _records_signature([rec_a], img_size=(16, 16), source_domain="real", split="val")
    sig_b = _records_signature([rec_b], img_size=(16, 16), source_domain="real", split="val")
    sig_other_split = _records_signature(
        [rec_a], img_size=(16, 16), source_domain="real", split="test"
    )

    assert sig_a != sig_b
    assert sig_a != sig_other_split

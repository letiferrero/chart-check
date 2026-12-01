from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.format import open_memmap
from PIL import Image

from chart_check.preprocessing import ISSUE_LABELS, encode_targets, prepare_image


def get_split_cache_dir(
    cache_root: str | Path,
    source_domain: str,
    split: str,
    img_size: tuple[int, int],
) -> Path:
    """Return the cache directory path for a given domain, split, and image size."""
    h, w = int(img_size[0]), int(img_size[1])
    return Path(cache_root) / source_domain / split / f"{h}x{w}"


def _extract_record_targets(record: dict[str, Any]) -> tuple[np.ndarray, float]:
    """Extract multi-label vector and binary issue indicator from a single record.

    Prioritizes the ``misleader`` field used by raw datasets, delegating encoding and
    unknown-label validation to ``encode_targets``.
    """
    raw_labels: Any = None
    for key in ("misleader", "labels", "issues"):
        if key in record and record[key] is not None:
            raw_labels = record[key]
            break

    if raw_labels is None:
        sample_labels: list[str] = []
    elif isinstance(raw_labels, str):
        stripped = raw_labels.strip()
        sample_labels = [stripped] if stripped else []
    elif isinstance(raw_labels, (list, tuple, set)):
        sample_labels = [str(item) for item in raw_labels if item is not None]
    else:
        sample_labels = [str(raw_labels)]

    targets_df = encode_targets([sample_labels])
    row = targets_df.iloc[0]

    y_cat = np.asarray(
        [row[label] for label in ISSUE_LABELS],
        dtype=np.float32,
    ).reshape(-1)

    if "is_misleading" in targets_df.columns:
        y_bin = float(row["is_misleading"])
    else:
        y_bin = 1.0 if float(np.sum(y_cat)) > 0.0 else 0.0

    return y_cat, y_bin


def _synthetic_records(dataset: Any, split: str) -> list[dict[str, Any]]:
    """Return records for an exact synthetic split without fallback or full-set default."""
    if isinstance(dataset, dict):
        if split not in dataset:
            raise KeyError(
                f"Requested split '{split}' not found in synthetic dataset. "
                f"Available splits: {list(dataset.keys())}"
            )
        split_data = dataset[split]
    else:
        raise ValueError(
            f"Synthetic dataset must map split names to split containers; "
            f"cannot resolve exact split '{split}' from {type(dataset).__name__}."
        )

    if hasattr(split_data, "to_dict"):
        return list(split_data.to_dict(orient="records"))
    if hasattr(split_data, "__iter__"):
        return [dict(item) for item in split_data]
    raise TypeError(f"Unsupported synthetic split container type: {type(split_data)}")


def _select_real_records(
    records: list[dict[str, Any]],
    max_samples: int | None,
) -> list[dict[str, Any]]:
    """Apply max_samples limit before loading or decoding images."""
    if max_samples is None:
        return records
    if max_samples < 0:
        raise ValueError(f"max_samples must be non-negative, got {max_samples}.")
    return records[:max_samples]


def _load_record_image(record: dict[str, Any], img_size: tuple[int, int]) -> np.ndarray:
    """Load and preprocess a single record image into uint8 (H, W, 3) in [0, 255]."""
    raw_img = record.get("image", record.get("img"))
    if raw_img is None and "image_path" in record:
        raw_img = record["image_path"]
    if isinstance(raw_img, np.ndarray):
        raw_img = Image.fromarray(raw_img)

    prepared = prepare_image(raw_img, size=img_size)
    arr = np.asarray(prepared)
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return arr


def build_split_cache(
    records: list[dict[str, Any]],
    output_dir: str | Path,
    img_size: tuple[int, int] = (224, 224),
    max_samples: int | None = None,
    chunk_size: int = 128,
) -> Path:
    """Build a disk-backed split cache incrementally to avoid large RAM spikes."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

    selected = _select_real_records(records, max_samples=max_samples)
    num_samples = len(selected)
    h, w = int(img_size[0]), int(img_size[1])
    num_labels = len(ISSUE_LABELS)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images_path = out_dir / "images.npy"
    y_cat_path = out_dir / "y_cat.npy"
    y_bin_path = out_dir / "y_bin.npy"

    x_memmap = open_memmap(
        images_path,
        mode="w+",
        dtype=np.uint8,
        shape=(num_samples, h, w, 3),
    )
    y_cat_arr = np.zeros((num_samples, num_labels), dtype=np.float32)
    y_bin_arr = np.zeros((num_samples,), dtype=np.float32)

    for start in range(0, num_samples, chunk_size):
        end = min(start + chunk_size, num_samples)
        chunk_imgs = np.empty((end - start, h, w, 3), dtype=np.uint8)
        for offset, idx in enumerate(range(start, end)):
            rec = selected[idx]
            chunk_imgs[offset] = _load_record_image(rec, img_size=(h, w))
            cat_vec, bin_val = _extract_record_targets(rec)
            y_cat_arr[idx] = cat_vec
            y_bin_arr[idx] = bin_val
        x_memmap[start:end] = chunk_imgs

    x_memmap.flush()
    del x_memmap

    np.save(y_cat_path, y_cat_arr)
    np.save(y_bin_path, y_bin_arr)

    meta = {
        "num_samples": num_samples,
        "img_size": [h, w],
        "num_labels": num_labels,
        "issue_labels": list(ISSUE_LABELS),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir


def load_cached_split(
    cache_dir: str | Path,
    mmap_images: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load cached images, multi-label targets, binary targets, and metadata."""
    cdir = Path(cache_dir)
    mmap_mode = "r" if mmap_images else None
    x_cache = np.load(cdir / "images.npy", mmap_mode=mmap_mode)
    y_cat = np.load(cdir / "y_cat.npy")
    y_bin = np.load(cdir / "y_bin.npy")
    meta_path = cdir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return x_cache, y_cat, y_bin, meta


def make_dataset_from_cached(
    x_cache: np.ndarray,
    y_targets: np.ndarray,
    batch_size: int = 32,
    shuffle: bool = False,
    seed: int = 42,
):
    """Create a tf.data.Dataset yielding float32 [0, 255] images and targets."""
    import tensorflow as tf

    dataset_size = int(x_cache.shape[0])

    def _generator():
        indices = np.arange(dataset_size)
        if shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(indices)
        for idx in indices:
            img = np.asarray(x_cache[idx], dtype=np.float32)
            target = np.asarray(y_targets[idx], dtype=np.float32)
            yield img, target

    output_signature = (
        tf.TensorSpec(shape=x_cache.shape[1:], dtype=tf.float32),
        tf.TensorSpec(shape=y_targets.shape[1:], dtype=tf.float32),
    )
    ds = tf.data.Dataset.from_generator(_generator, output_signature=output_signature)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

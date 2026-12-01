from __future__ import annotations

import hashlib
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

    Prioritizes ``misleader`` and delegates encoding and unknown-label validation
    to ``encode_targets``.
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
    elif hasattr(dataset, "columns") and "split" in dataset.columns:
        available = sorted(
            {str(s) for s in dataset["split"].dropna().unique()}
        )
        matched = dataset[dataset["split"] == split]
        if matched.empty:
            raise KeyError(
                f"Requested split '{split}' not found in synthetic dataset. "
                f"Available splits: {available}"
            )
        split_data = matched
    else:
        raise ValueError(
            f"Synthetic dataset does not support exact split selection for '{split}' "
            f"from type {type(dataset).__name__}."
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


def _resolve_image_candidate(
    raw_img: Any,
    data_root: str | Path | None = None,
    source_domain: str | None = None,
) -> Any:
    """Resolve an image reference (PIL Image, ndarray, or path) into an openable source."""
    if isinstance(raw_img, (str, Path)):
        path_obj = Path(raw_img)
        if not path_obj.is_absolute() and data_root is not None:
            root_path = Path(data_root)
            if source_domain == "synthetic":
                candidates = [
                    root_path / "synthetic" / path_obj,
                    root_path / path_obj,
                ]
            elif source_domain is not None:
                candidates = [
                    root_path / source_domain / path_obj,
                    root_path / path_obj,
                ]
            else:
                candidates = [root_path / path_obj]

            for cand in candidates:
                if cand.exists():
                    path_obj = cand
                    break
            else:
                path_obj = candidates[0]

        with Image.open(path_obj) as opened:
            return opened.copy()

    if isinstance(raw_img, np.ndarray):
        return Image.fromarray(raw_img)

    return raw_img


def _load_record_image(
    record: dict[str, Any],
    img_size: tuple[int, int],
    data_root: str | Path | None = None,
    source_domain: str | None = None,
) -> np.ndarray:
    """Load and preprocess a single record image into uint8 (H, W, 3) in [0, 255]."""
    raw_img: Any = None
    for key in ("image", "img"):
        if key in record and record[key] is not None:
            raw_img = record[key]
            break

    if raw_img is None:
        for path_key in ("image_path", "filepath", "file_path", "path"):
            if path_key in record and record[path_key]:
                raw_img = record[path_key]
                break

    if raw_img is None:
        raise KeyError(
            f"Record missing image or image path in keys: {list(record.keys())}"
        )

    domain = source_domain or record.get("source_domain")
    resolved = _resolve_image_candidate(
        raw_img=raw_img,
        data_root=data_root,
        source_domain=domain,
    )
    prepared = prepare_image(resolved, size=img_size)
    arr = np.asarray(prepared)
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return arr


def _records_signature(
    records: list[dict[str, Any]],
    img_size: tuple[int, int],
    source_domain: str | None = None,
    split: str | None = None,
) -> str:
    """Build a deterministic fingerprint of selected records, order, and context."""
    digest = hashlib.sha256()
    context = {
        "img_size": [int(img_size[0]), int(img_size[1])],
        "count": len(records),
        "source_domain": source_domain,
        "split": split,
    }
    digest.update(json.dumps(context, sort_keys=True).encode("utf-8"))

    for pos, rec in enumerate(records):
        rec_domain = rec.get("source_domain") or source_domain
        rec_split = rec.get("split") or split
        rec_id = (
            rec.get("id")
            or rec.get("image_path")
            or rec.get("filepath")
            or rec.get("file_path")
            or rec.get("path")
            or ""
        )
        labels = rec.get("misleader", rec.get("labels", rec.get("issues", [])))
        if isinstance(labels, str):
            norm_labels = [labels]
        elif isinstance(labels, (list, tuple, set)):
            norm_labels = sorted(str(x) for x in labels if x is not None)
        else:
            norm_labels = [str(labels)] if labels is not None else []

        payload = json.dumps(
            {
                "pos": pos,
                "original_index": rec.get("original_index"),
                "source_domain": rec_domain,
                "split": rec_split,
                "id": str(rec_id),
                "labels": norm_labels,
            },
            sort_keys=True,
        )
        digest.update(payload.encode("utf-8"))

    return digest.hexdigest()


def _is_valid_complete_cache(
    out_dir: Path,
    expected_samples: int,
    img_size: tuple[int, int],
    expected_signature: str,
) -> bool:
    """Verify existing cache artifacts, completeness flag, and record identity."""
    meta_path = out_dir / "meta.json"
    images_path = out_dir / "images.npy"
    y_cat_path = out_dir / "y_cat.npy"
    y_bin_path = out_dir / "y_bin.npy"

    if not (
        meta_path.exists()
        and images_path.exists()
        and y_cat_path.exists()
        and y_bin_path.exists()
    ):
        return False

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        x_arr = np.load(images_path, mmap_mode="r")
        y_cat_arr = np.load(y_cat_path, mmap_mode="r")
        y_bin_arr = np.load(y_bin_path, mmap_mode="r")
    except Exception:
        return False

    h, w = int(img_size[0]), int(img_size[1])
    num_labels = len(ISSUE_LABELS)

    if meta.get("status") != "complete":
        return False
    if meta.get("num_samples") != expected_samples:
        return False
    if meta.get("img_size") != [h, w]:
        return False
    if meta.get("issue_labels") != list(ISSUE_LABELS):
        return False
    if meta.get("records_signature") != expected_signature:
        return False

    if x_arr.shape != (expected_samples, h, w, 3):
        return False
    if y_cat_arr.shape != (expected_samples, num_labels):
        return False
    if y_bin_arr.shape != (expected_samples,):
        return False

    return True


def build_split_cache(
    records: list[dict[str, Any]],
    output_dir: str | Path,
    img_size: tuple[int, int] = (224, 224),
    max_samples: int | None = None,
    chunk_size: int = 128,
    overwrite: bool = False,
    data_root: str | Path | None = None,
    source_domain: str | None = None,
    split: str | None = None,
    log_every: int = 0,
) -> Path:
    """Build or reuse a disk-backed split cache incrementally."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    if log_every < 0:
        raise ValueError(f"log_every must be non-negative, got {log_every}.")

    selected = _select_real_records(records, max_samples=max_samples)
    num_samples = len(selected)
    h, w = int(img_size[0]), int(img_size[1])
    num_labels = len(ISSUE_LABELS)
    signature = _records_signature(
        selected,
        img_size=(h, w),
        source_domain=source_domain,
        split=split,
    )

    out_dir = Path(output_dir)
    if not overwrite and _is_valid_complete_cache(
        out_dir=out_dir,
        expected_samples=num_samples,
        img_size=(h, w),
        expected_signature=signature,
    ):
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    # Mark incomplete before touching/recreating arrays so failures cannot reuse stale state.
    meta_path.write_text(
        json.dumps(
            {
                "status": "in_progress",
                "num_samples": num_samples,
                "img_size": [h, w],
                "num_labels": num_labels,
                "issue_labels": list(ISSUE_LABELS),
                "records_signature": signature,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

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
            chunk_imgs[offset] = _load_record_image(
                rec,
                img_size=(h, w),
                data_root=data_root,
                source_domain=source_domain,
            )
            cat_vec, bin_val = _extract_record_targets(rec)
            y_cat_arr[idx] = cat_vec
            y_bin_arr[idx] = bin_val
            if log_every and ((idx + 1) % log_every == 0 or (idx + 1) == num_samples):
                print(f"[cache] Processed {idx + 1}/{num_samples} samples in {out_dir}")
        x_memmap[start:end] = chunk_imgs

    x_memmap.flush()
    del x_memmap

    np.save(y_cat_path, y_cat_arr)
    np.save(y_bin_path, y_bin_arr)

    meta = {
        "status": "complete",
        "num_samples": num_samples,
        "img_size": [h, w],
        "num_labels": num_labels,
        "issue_labels": list(ISSUE_LABELS),
        "records_signature": signature,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir


def load_cached_split(
    cache_dir: str | Path,
    mmap_images: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load a verified complete split cache, rejecting incomplete or malformed caches."""
    cdir = Path(cache_dir)
    meta_path = cdir / "meta.json"
    images_path = cdir / "images.npy"
    y_cat_path = cdir / "y_cat.npy"
    y_bin_path = cdir / "y_bin.npy"

    if not meta_path.exists():
        raise ValueError(f"Cache metadata missing at '{meta_path}'.")
    if not images_path.exists() or not y_cat_path.exists() or not y_bin_path.exists():
        raise FileNotFoundError(
            f"Missing cache array files in '{cdir}'."
        )

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid cache metadata JSON in '{meta_path}': {exc}") from exc

    if meta.get("status") != "complete":
        raise ValueError(
            f"Refusing to load incomplete cache at '{cdir}' (status={meta.get('status')!r})."
        )

    num_samples = meta.get("num_samples")
    img_size = meta.get("img_size")
    if (
        not isinstance(num_samples, int)
        or num_samples < 0
        or not isinstance(img_size, list)
        or len(img_size) != 2
    ):
        raise ValueError(f"Malformed metadata dimensions in '{meta_path}'.")

    h, w = int(img_size[0]), int(img_size[1])
    num_labels = len(ISSUE_LABELS)

    mmap_mode = "r" if mmap_images else None
    x_cache = np.load(images_path, mmap_mode=mmap_mode)
    y_cat = np.load(y_cat_path)
    y_bin = np.load(y_bin_path)

    if x_cache.shape != (num_samples, h, w, 3):
        raise ValueError(
            f"Unexpected images shape {x_cache.shape}; expected {(num_samples, h, w, 3)}."
        )
    if y_cat.shape != (num_samples, num_labels):
        raise ValueError(
            f"Unexpected y_cat shape {y_cat.shape}; expected {(num_samples, num_labels)}."
        )
    if y_bin.shape != (num_samples,):
        raise ValueError(
            f"Unexpected y_bin shape {y_bin.shape}; expected {(num_samples,)}."
        )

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

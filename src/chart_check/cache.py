from pathlib import Path
from typing import Callable

import numpy as np
import tensorflow as tf


def get_split_cache_dir(
    cache_root: str | Path,
    source_domain: str,
    split: str,
    img_size: tuple[int, int] = (224, 224),
) -> Path:
    """Resolve the cache directory path for a given domain, split, and image size.

    Args:
        cache_root: Base directory where cached splits are stored.
        source_domain: Dataset domain identifier (e.g., ``"synthetic"`` or ``"real"``).
        split: Dataset split name (e.g., ``"train"``, ``"train_small"``, or ``"val"``).
        img_size: Target ``(height, width)`` tuple used during preprocessing.

    Returns:
        Path to ``<cache_root>/<source_domain>/<split>/<height>x<width>``.
    """
    height, width = img_size
    return Path(cache_root) / source_domain / split / f"{height}x{width}"


def load_cached_split(
    cache_dir: str | Path,
    mmap_images: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Load preprocessed cache arrays from disk for a single split.

    Expects ``images_uint8.npy`` and ``y_categories.npy`` in ``cache_dir``.
    Optional arrays ``y_binary.npy`` and ``source_domain.npy`` are loaded when present.

    Args:
        cache_dir: Directory containing the cached ``.npy`` files for a split.
        mmap_images: If ``True``, memory-map ``images_uint8.npy`` in read-only mode
            to keep host RAM usage low on large splits.

    Returns:
        Tuple of ``(images_uint8, y_categories, y_binary, source_domain)``, where
        ``y_categories`` (and ``y_binary`` when present) are cast to ``float32``.

    Raises:
        FileNotFoundError: If ``images_uint8.npy`` or ``y_categories.npy`` is missing.
    """
    cache_path = Path(cache_dir)
    images_path = cache_path / "images_uint8.npy"
    categories_path = cache_path / "y_categories.npy"
    binary_path = cache_path / "y_binary.npy"
    domain_path = cache_path / "source_domain.npy"

    if not images_path.exists():
        raise FileNotFoundError(f"Missing cached images file: {images_path}")
    if not categories_path.exists():
        raise FileNotFoundError(f"Missing cached categories file: {categories_path}")

    mmap_mode = "r" if mmap_images else None
    images = np.load(images_path, mmap_mode=mmap_mode)
    y_categories = np.load(categories_path).astype(np.float32)
    y_binary = np.load(binary_path).astype(np.float32) if binary_path.exists() else None
    source_domain = np.load(domain_path) if domain_path.exists() else None

    return images, y_categories, y_binary, source_domain


def make_dataset_from_cached(
    x_cache: np.ndarray,
    y_targets: np.ndarray,
    batch_size: int = 32,
    shuffle: bool = True,
    seed: int = 42,
) -> tf.data.Dataset:
    """Create a batched and prefetched ``tf.data.Dataset`` from cached arrays.

    Pixel values remain on the ``0-255`` scale cast to ``float32`` without extra
    rescaling, because ``EfficientNetB0`` applies its own internal preprocessing.

    Args:
        x_cache: Array or memmap of shape ``(N, H, W, C)`` containing ``0-255`` images.
        y_targets: Target array of shape ``(N, num_labels)`` (or ``(N, ...)``).
        batch_size: Number of samples per batch.
        shuffle: Whether to shuffle sample indices each time the generator is iterated.
        seed: Random seed used when ``shuffle=True``.

    Returns:
        Prefetched ``tf.data.Dataset`` yielding ``(x_batch, y_batch)`` ``float32`` tensors.

    Raises:
        ValueError: If ``x_cache`` and ``y_targets`` have different sample counts.
    """
    num_samples = len(y_targets)
    if len(x_cache) != num_samples:
        raise ValueError(
            f"Mismatch between x_cache ({len(x_cache)}) and y_targets ({num_samples})"
        )

    def _generator():
        indices = np.arange(num_samples)
        if shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(indices)
        for idx in indices:
            # Preserve 0-255 range without dividing by 255 for EfficientNetB0
            x_item = tf.cast(x_cache[idx], tf.float32)
            y_item = tf.cast(y_targets[idx], tf.float32)
            yield x_item, y_item

    output_signature = (
        tf.TensorSpec(shape=(*x_cache.shape[1:],), dtype=tf.float32),
        tf.TensorSpec(shape=(*y_targets.shape[1:],), dtype=tf.float32),
    )
    dataset = tf.data.Dataset.from_generator(_generator, output_signature=output_signature)
    return dataset.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)


def build_split_cache(
    records: list[dict],
    prepare_image_fn: Callable[[object, tuple[int, int]], np.ndarray],
    extract_targets_fn: Callable[[dict], tuple[np.ndarray, float | int, str]],
    cache_dir: str | Path,
    img_size: tuple[int, int] = (224, 224),
    log_every: int = 1000,
    overwrite: bool = False,
) -> Path:
    """Preprocess dataset records and save ``uint8`` image and target arrays to disk.

    Writes ``images_uint8.npy``, ``y_categories.npy``, ``y_binary.npy``, and
    ``source_domain.npy`` inside ``cache_dir``.

    Args:
        records: Iterable/sequence of dataset items to preprocess.
        prepare_image_fn: Callable taking ``(record, (height, width))`` and returning
            an RGB image array or PIL image in the ``0-255`` range.
        extract_targets_fn: Callable taking ``record`` and returning
            ``(y_categories, y_binary, source_domain)``.
        cache_dir: Destination directory for the generated ``.npy`` files.
        img_size: Target ``(height, width)`` dimensions for resized images.
        log_every: Log progress every ``log_every`` items (``0`` disables periodic logs).
        overwrite: If ``False`` and all cache files already exist, skip regeneration.

    Returns:
        Path to ``cache_dir``.
    """
    output_dir = Path(cache_dir)
    images_path = output_dir / "images_uint8.npy"
    categories_path = output_dir / "y_categories.npy"
    binary_path = output_dir / "y_binary.npy"
    domain_path = output_dir / "source_domain.npy"

    if (
        not overwrite
        and images_path.exists()
        and categories_path.exists()
        and binary_path.exists()
        and domain_path.exists()
    ):
        print(f"[cache] Cache already exists at {output_dir}, skipping generation.")
        return output_dir

    output_dir.mkdir(parents=True, exist_ok=True)
    height, width = img_size
    total = len(records)

    # Store images as uint8 to keep cache size compact on disk and in memory
    images_arr = np.empty((total, height, width, 3), dtype=np.uint8)
    categories_list: list[np.ndarray] = []
    binary_list: list[float] = []
    domains_list: list[str] = []

    print(f"[cache] Starting preprocessing of {total} images at ({height}, {width})...")
    for idx, record in enumerate(records, start=1):
        img_prepared = prepare_image_fn(record, (height, width))
        img_uint8 = np.asarray(img_prepared, dtype=np.uint8)
        y_cat, y_bin, domain = extract_targets_fn(record)

        images_arr[idx - 1] = img_uint8
        categories_list.append(np.asarray(y_cat, dtype=np.float32))
        binary_list.append(float(y_bin))
        domains_list.append(str(domain))

        if log_every > 0 and (idx % log_every == 0 or idx == total):
            print(f"[cache] {idx}/{total} done")

    np.save(images_path, images_arr)
    np.save(categories_path, np.stack(categories_list, axis=0))
    np.save(binary_path, np.asarray(binary_list, dtype=np.float32))
    np.save(domain_path, np.asarray(domains_list))
    print(f"[cache] Saved cache to {output_dir}")
    return output_dir

import argparse
import json
import sys
from pathlib import Path

import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chart_check.cache import (
    get_split_cache_dir,
    load_cached_split,
    make_dataset_from_cached,
)
from chart_check.model import build_efficientnet_b0_multilabel_model
from chart_check.preprocessing import ISSUE_LABELS


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for multi-label model training."""
    parser = argparse.ArgumentParser(
        description="Train EfficientNetB0 multi-label issue detector from cached splits."
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        required=True,
        help="Root directory containing preprocessed split caches (local or Drive).",
    )
    parser.add_argument(
        "--domain",
        type=str,
        default="synthetic",
        help="Source domain name inside cache-root (default: synthetic).",
    )
    parser.add_argument(
        "--train-split",
        type=str,
        default="train_small",
        help="Training split folder name (default: train_small).",
    )
    parser.add_argument(
        "--val-split",
        type=str,
        default="val",
        help="Validation split folder name (default: val).",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        nargs=2,
        default=[224, 224],
        metavar=("HEIGHT", "WIDTH"),
        help="Target image size as HEIGHT WIDTH (default: 224 224).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for training and validation datasets (default: 32).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs (default: 10).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Adam optimizer learning rate (default: 1e-3).",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout rate before the sigmoid classification head (default: 0.2).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for BinaryAccuracy (default: 0.5).",
    )
    parser.add_argument(
        "--base-trainable",
        action="store_true",
        help="Allow fine-tuning the EfficientNetB0 backbone.",
    )
    parser.add_argument(
        "--fine-tune-last-n",
        type=int,
        default=0,
        help="If --base-trainable is set and >0, unfreeze only the last N backbone layers.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="imagenet",
        help="Pretrained weights for EfficientNetB0 ('imagenet' or 'none').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling and reproducibility (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/multilabel_run"),
        help="Directory where checkpoints, weights, and training history are saved.",
    )
    parser.add_argument(
        "--no-mmap",
        action="store_true",
        help="Load cached images into memory instead of using read-only memmap.",
    )
    return parser.parse_args()


def main() -> None:
    """Load cached train/validation splits, build model, and run training."""
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    img_size = (int(args.img_size[0]), int(args.img_size[1]))
    mmap_images = not args.no_mmap
    weights = None if args.weights.lower() == "none" else args.weights

    train_cache_dir = get_split_cache_dir(
        cache_root=args.cache_root,
        source_domain=args.domain,
        split=args.train_split,
        img_size=img_size,
    )
    val_cache_dir = get_split_cache_dir(
        cache_root=args.cache_root,
        source_domain=args.domain,
        split=args.val_split,
        img_size=img_size,
    )

    x_train, y_train_cat, _, _ = load_cached_split(train_cache_dir, mmap_images=mmap_images)
    x_val, y_val_cat, _, _ = load_cached_split(val_cache_dir, mmap_images=mmap_images)

    num_labels = y_train_cat.shape[-1] if y_train_cat.ndim > 1 else len(ISSUE_LABELS)
    if y_val_cat.shape[-1] != num_labels:
        raise ValueError(
            f"Label count mismatch between train ({y_train_cat.shape[-1]}) "
            f"and val ({y_val_cat.shape[-1]})."
        )

    train_ds = make_dataset_from_cached(
        x_cache=x_train,
        y_targets=y_train_cat,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
    )
    val_ds = make_dataset_from_cached(
        x_cache=x_val,
        y_targets=y_val_cat,
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.seed,
    )

    model = build_efficientnet_b0_multilabel_model(
        num_labels=num_labels,
        input_shape=(img_size[0], img_size[1], 3),
        dropout_rate=args.dropout,
        learning_rate=args.learning_rate,
        threshold=args.threshold,
        base_trainable=args.base_trainable,
        fine_tune_last_n_layers=args.fine_tune_last_n,
        weights=weights,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_weights_path = output_dir / "best_model.weights.h5"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_weights_path),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    history_serializable = {
        metric: [float(val) for val in values]
        for metric, values in history.history.items()
    }
    history_path = output_dir / "history.json"
    history_path.write_text(json.dumps(history_serializable, indent=2), encoding="utf-8")
    print(f"[train] Saved training history to {history_path}")
    print(f"[train] Best weights checkpoint at {best_weights_path}")


if __name__ == "__main__":
    main()

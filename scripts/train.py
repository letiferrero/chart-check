from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.metrics import AUC, BinaryAccuracy

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chart_check.cache import (  # noqa: E402
    get_split_cache_dir,
    load_cached_split,
    make_dataset_from_cached,
)
from chart_check.model import build_efficientnet_b0_multilabel_model  # noqa: E402
from chart_check.preprocessing import ISSUE_LABELS  # noqa: E402


def build_binary_efficientnet_b0_model(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    dropout_rate: float = 0.2,
    learning_rate: float = 1e-3,
    threshold: float = 0.5,
    base_trainable: bool = False,
    fine_tune_last_n_layers: int = 0,
    freeze_batch_norm: bool = True,
    weights: str | None = "imagenet",
) -> tf.keras.Model:
    """Build and compile an EfficientNetB0 binary classifier for ``is_misleading``."""
    base_model = EfficientNetB0(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
    )

    if not base_trainable:
        base_model.trainable = False
    else:
        base_model.trainable = True
        cutoff = (
            max(0, len(base_model.layers) - fine_tune_last_n_layers)
            if fine_tune_last_n_layers > 0
            else 0
        )
        for idx, layer in enumerate(base_model.layers):
            if isinstance(layer, layers.BatchNormalization) and freeze_batch_norm:
                layer.trainable = False
            else:
                layer.trainable = idx >= cutoff

    inputs = layers.Input(shape=input_shape, dtype=tf.float32, name="image_0_255")
    x = base_model(inputs)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="is_misleading_prob")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="efficientnet_b0_binary")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            BinaryAccuracy(threshold=threshold, name="binary_accuracy"),
            AUC(multi_label=False, name="auc"),
        ],
    )
    return model


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for binary or multi-label training."""
    parser = argparse.ArgumentParser(
        description=(
            "Train EfficientNetB0 from cached splits (depends on chart_check.cache "
            "from the cache PR). Supports both binary 'is_misleading' baseline and "
            "multi-label issue detection."
        )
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
        default="train",
        help="Exact training split folder name inside domain cache (default: train).",
    )
    parser.add_argument(
        "--val-split",
        type=str,
        default="val",
        help="Exact validation split folder name inside domain cache (default: val).",
    )
    parser.add_argument(
        "--target-mode",
        type=str,
        choices=["binary", "multilabel"],
        default="binary",
        help=(
            "Training target mode: 'binary' predicts is_misleading (1 sigmoid output, "
            "BCE) as the initial baseline; 'multilabel' predicts ISSUE_LABELS."
        ),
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
        "--no-freeze-bn",
        action="store_true",
        help="Allow BatchNormalization layers to be trainable when fine-tuning.",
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
        default=Path("outputs/training_run"),
        help=(
            "Directory where checkpoints, config, and history are saved. "
            "On Colab, pass a persistent Google Drive path (e.g. "
            "/content/drive/MyDrive/chart_check/runs/...) so artifacts survive runtime resets."
        ),
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help=(
            "Optional path to a saved weights file (.weights.h5) to load after "
            "initializing model and optimizer variables for continuation runs."
        ),
    )
    parser.add_argument(
        "--initial-epoch",
        type=int,
        default=0,
        help="Starting epoch index when resuming training (default: 0).",
    )
    parser.add_argument(
        "--no-mmap",
        action="store_true",
        help="Load cached images into memory instead of using read-only memmap.",
    )
    return parser.parse_args()


def _prepare_targets(
    y_cat: np.ndarray,
    y_bin: np.ndarray,
    target_mode: str,
) -> tuple[np.ndarray, int]:
    """Select and shape target arrays for binary or multi-label mode."""
    if target_mode == "binary":
        bin_arr = np.asarray(y_bin, dtype=np.float32).reshape(-1, 1)
        if bin_arr.shape[0] == 0 and y_cat.shape[0] > 0:
            bin_arr = (np.sum(y_cat, axis=-1, keepdims=True) > 0.0).astype(np.float32)
        return bin_arr, 1

    cat_arr = np.asarray(y_cat, dtype=np.float32)
    if cat_arr.ndim == 1:
        cat_arr = cat_arr.reshape(-1, len(ISSUE_LABELS))
    return cat_arr, int(cat_arr.shape[-1])


def _save_run_metadata(
    output_dir: Path,
    args: argparse.Namespace,
    num_outputs: int,
    train_cache_dir: Path,
    val_cache_dir: Path,
) -> Path:
    """Persist CLI arguments, target mode, and ordered ISSUE_LABELS for reproducibility."""
    serializable_args: dict[str, Any] = {}
    for key, value in vars(args).items():
        serializable_args[key] = str(value) if isinstance(value, Path) else value

    payload: dict[str, Any] = {
        "args": serializable_args,
        "target_mode": args.target_mode,
        "num_outputs": num_outputs,
        "issue_labels": list(ISSUE_LABELS),
        "train_cache_dir": str(train_cache_dir),
        "val_cache_dir": str(val_cache_dir),
    }
    config_path = output_dir / "run_config.json"
    config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return config_path


def _initialize_model_and_optimizer(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
) -> None:
    """Build model weights and optimizer state/slot variables before loading checkpoints."""
    sample_batch = next(iter(train_ds.take(1)), None)
    if sample_batch is not None:
        x_batch, _ = sample_batch
        _ = model(x_batch, training=False)
    if model.optimizer is not None and model.trainable_variables:
        model.optimizer.build(model.trainable_variables)


def main() -> None:
    """Load cached train/validation splits, build model, and run training."""
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    img_size = (int(args.img_size[0]), int(args.img_size[1]))
    mmap_images = not args.no_mmap
    freeze_bn = not args.no_freeze_bn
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

    if not train_cache_dir.exists() or not val_cache_dir.exists():
        raise FileNotFoundError(
            f"Missing cached split directory. Expected '{train_cache_dir}' and "
            f"'{val_cache_dir}'. Build split caches first via chart_check.cache / "
            "scripts/prepare_cache.py."
        )

    x_train, y_train_cat, y_train_bin, _ = load_cached_split(
        train_cache_dir, mmap_images=mmap_images
    )
    x_val, y_val_cat, y_val_bin, _ = load_cached_split(
        val_cache_dir, mmap_images=mmap_images
    )

    y_train, train_outputs = _prepare_targets(y_train_cat, y_train_bin, args.target_mode)
    y_val, val_outputs = _prepare_targets(y_val_cat, y_val_bin, args.target_mode)

    if train_outputs != val_outputs:
        raise ValueError(
            f"Target dimension mismatch between train ({train_outputs}) "
            f"and val ({val_outputs})."
        )

    train_ds = make_dataset_from_cached(
        x_cache=x_train,
        y_targets=y_train,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
    )
    val_ds = make_dataset_from_cached(
        x_cache=x_val,
        y_targets=y_val,
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.seed,
    )

    if args.target_mode == "binary":
        model = build_binary_efficientnet_b0_model(
            input_shape=(img_size[0], img_size[1], 3),
            dropout_rate=args.dropout,
            learning_rate=args.learning_rate,
            threshold=args.threshold,
            base_trainable=args.base_trainable,
            fine_tune_last_n_layers=args.fine_tune_last_n,
            freeze_batch_norm=freeze_bn,
            weights=weights,
        )
    else:
        model = build_efficientnet_b0_multilabel_model(
            num_labels=train_outputs,
            input_shape=(img_size[0], img_size[1], 3),
            dropout_rate=args.dropout,
            learning_rate=args.learning_rate,
            threshold=args.threshold,
            base_trainable=args.base_trainable,
            fine_tune_last_n_layers=args.fine_tune_last_n,
            freeze_batch_norm=freeze_bn,
            weights=weights,
        )

    _initialize_model_and_optimizer(model, train_ds)

    if args.resume_from is not None:
        model.load_weights(str(args.resume_from))
        print(f"[train] Resumed model & optimizer state from {args.resume_from}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = _save_run_metadata(
        output_dir=output_dir,
        args=args,
        num_outputs=train_outputs,
        train_cache_dir=train_cache_dir,
        val_cache_dir=val_cache_dir,
    )

    best_weights_path = output_dir / "best_model.weights.h5"
    latest_weights_path = output_dir / "latest_epoch_{epoch:02d}.weights.h5"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_weights_path),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(latest_weights_path),
            save_best_only=False,
            save_weights_only=True,
            verbose=0,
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
        initial_epoch=args.initial_epoch,
        callbacks=callbacks,
    )

    history_serializable = {
        metric: [float(val) for val in values]
        for metric, values in history.history.items()
    }
    history_path = output_dir / "history.json"
    history_path.write_text(json.dumps(history_serializable, indent=2), encoding="utf-8")
    print(f"[train] Saved run config to {config_path}")
    print(f"[train] Saved training history to {history_path}")
    print(f"[train] Best validation checkpoint at {best_weights_path}")
    print(f"[train] Per-epoch continuation checkpoints pattern: {latest_weights_path}")


if __name__ == "__main__":
    main()

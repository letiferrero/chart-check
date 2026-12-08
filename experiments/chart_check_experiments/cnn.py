"""Training of the CNN from scratch, following Diogo Borges's notebooks.

The recipe, for all three regimes:

- architecture: the saved one (5 blocks of 2 conv 3x3 + BN + ReLU + max-pool,
  32..512 filters, global average pooling, dense 256 and 128 with dropout 0.3,
  13 logits); 4,884,077 parameters, random initialisation with seed 42;
- loss (`unweighted_joint_bce`): binary cross-entropy on every image, plus the
  12-category cross-entropy averaged only over the truly misleading images;
- Adam, batch 32, training set reshuffled every epoch (buffer = whole set,
  seed 42), no augmentation, no class weights;
- at most 50 epochs; after each one the validation binary macro-F1 (threshold
  0.5) is computed; the best epoch is kept (`best_binary.weights.h5`) and
  training stops after 20 epochs without improvement;
- A: synthetic 10k, lr 1e-3, selected on synthetic validation;
  B: real train, lr 1e-3, selected on real validation;
  C: A's best weights, then real train with a new Adam at lr 1e-4, selected on
  real validation.

Exact numbers will not match the recorded run bit for bit (GPU kernels,
library versions), but the procedure is the same.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .metrics import binary_metrics, multilabel_metrics
from .registry import MODELS

SEED = 42
BATCH_SIZE = 32
MAX_EPOCHS = 50
PATIENCE = 20
LEARNING_RATES = {"synthetic": 1e-3, "real_only": 1e-3, "real_after_synthetic": 1e-4}


def unweighted_joint_bce(y_true, y_pred):
    import tensorflow as tf
    y_true = tf.cast(y_true, tf.float32)
    binary_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
        labels=y_true[:, :1], logits=y_pred[:, :1]))
    category_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
        labels=y_true[:, 1:], logits=y_pred[:, 1:]), axis=1)
    misleading = y_true[:, 0]
    conditional = tf.math.divide_no_nan(tf.reduce_sum(category_loss * misleading), tf.reduce_sum(misleading))
    return binary_loss + conditional


def build_model():
    """The recorded architecture, randomly initialised with seed 42."""
    import keras
    from .inference import cnn_architecture
    keras.utils.set_random_seed(SEED)
    model = cnn_architecture(MODELS["cnn_A"].extra["architecture"])
    fresh = keras.models.clone_model(model)          # new random weights, same layers
    assert fresh.count_params() == 4_884_077
    return fresh


def dataset(images, targets, shuffle):
    """tf.data pipeline. `images`: a list of loader callables or an (n, 224, 224, 3) array."""
    import tensorflow as tf
    n = len(targets)
    if isinstance(images, np.ndarray):
        data = tf.data.Dataset.from_tensor_slices((images, targets))
        if shuffle:
            data = data.shuffle(n, seed=SEED, reshuffle_each_iteration=True)
    else:                                            # lazy: load each image when needed
        def load(i):
            return images[int(i)]()
        data = tf.data.Dataset.range(n)
        if shuffle:
            data = data.shuffle(n, seed=SEED, reshuffle_each_iteration=True)
        data = data.map(lambda i: (tf.ensure_shape(tf.numpy_function(load, [i], tf.float32), (224, 224, 3)),
                                   tf.gather(targets, i)), num_parallel_calls=tf.data.AUTOTUNE)
    return data.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def train(model, train_images, train_targets, val_images, val_targets, learning_rate, out_dir,
          max_epochs=MAX_EPOCHS, patience=PATIENCE, log=print):
    """One training phase; returns the history and leaves `model` at its best epoch."""
    import keras
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_targets = np.asarray(train_targets, np.float32)
    val_targets = np.asarray(val_targets, np.float32)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss=unweighted_joint_bce)
    train_data = dataset(train_images, train_targets, shuffle=True)
    val_data = dataset(val_images, val_targets, shuffle=False)
    best, best_epoch, best_categories, history = -1.0, 0, -1.0, []
    for epoch in range(1, max_epochs + 1):
        fit = model.fit(train_data, epochs=1, verbose=0)
        logits = model.predict(val_data, verbose=0)
        p = 1 / (1 + np.exp(-logits.astype(np.float64)))
        y = val_targets[:, 0].astype(bool)
        binary = binary_metrics(y, p[:, 0])["macro_f1"]
        categories = multilabel_metrics(val_targets[y, 1:], p[y, 1:])["macro_f1"]
        row = {"epoch": epoch, "loss": float(fit.history["loss"][0]),
               "val_binary_macro_f1": binary, "val_category_macro_f1": categories}
        if binary > best:
            best, best_epoch = binary, epoch
            model.save_weights(out_dir / "best_binary.weights.h5")
        if categories > best_categories:
            best_categories = categories
            model.save_weights(out_dir / "best_categories.weights.h5")
        row["selected_so_far"] = best_epoch
        history.append(row)
        log(f"epoch {epoch}: loss {row['loss']:.4f}, val binary macro-F1 {binary:.4f}, "
            f"val category macro-F1 {categories:.4f} (best epoch {best_epoch})")
        if epoch - best_epoch >= patience:
            log(f"no improvement for {patience} epochs: stop")
            break
    with open(out_dir / "training_history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    model.load_weights(out_dir / "best_binary.weights.h5")
    (out_dir / "selection.json").write_text(json.dumps(
        {"selected_epoch": best_epoch, "val_binary_macro_f1": best, "learning_rate": learning_rate}, indent=2))
    return history

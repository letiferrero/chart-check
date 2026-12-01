import sys
from pathlib import Path

import pytest

tf = pytest.importorskip("tensorflow")
import numpy as np

from chart_check.model import build_efficientnet_b0_multilabel_model

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if SCRIPTS_DIR.exists() and str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from train import _initialize_model_and_optimizer  # noqa: E402


def _adam_slot_arrays(optimizer) -> list[np.ndarray]:
    """Extract sorted optimizer variable arrays (iterations + m/v slot variables)."""
    arrays = [np.asarray(var.numpy()) for var in optimizer.variables]
    arrays.sort(key=lambda arr: (arr.ndim, arr.size, float(np.sum(np.abs(arr))))))
    return arrays


def test_deterministic_inference_and_bn_eval_stability():
    tf.keras.utils.set_random_seed(42)

    model = build_efficientnet_b0_multilabel_model(
        num_labels=4,
        input_shape=(32, 32, 3),
        dropout_rate=0.2,
        base_trainable=True,
        fine_tune_last_n_layers=5,
        freeze_batch_norm=True,
        weights=None,
    )

    x = np.random.default_rng(123).uniform(0.0, 255.0, size=(6, 32, 32, 3)).astype(
        np.float32
    )
    y = np.zeros((6, 4), dtype=np.float32)

    pred_1 = model.predict(x, verbose=0)
    pred_2 = model.predict(x, verbose=0)
    assert np.allclose(pred_1, pred_2, atol=1e-6)

    bn_submodels = [layer for layer in model.layers if hasattr(layer, "layers")]
    moving_means_before = []
    for submodel in bn_submodels:
        for layer in submodel.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                moving_means_before.append(layer.moving_mean.numpy().copy())

    model.evaluate(x, y, batch_size=2, verbose=0)

    idx = 0
    for submodel in bn_submodels:
        for layer in submodel.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                assert np.allclose(
                    layer.moving_mean.numpy(), moving_means_before[idx], atol=1e-7
                )
                idx += 1


def test_training_continuation_restores_full_optimizer_state_and_next_step(tmp_path):
    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 255.0, size=(4, 32, 32, 3)).astype(np.float32)
    y = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x, y))
        .batch(2, drop_remainder=False)
    )

    # 1. Uninterrupted reference run across 2 epochs.
    tf.keras.utils.set_random_seed(99)
    ref_model = build_efficientnet_b0_multilabel_model(
        num_labels=4,
        input_shape=(32, 32, 3),
        dropout_rate=0.0,
        learning_rate=1e-3,
        weights=None,
    )
    ref_model.fit(train_ds, epochs=2, shuffle=False, verbose=0)

    # 2. Interrupted run: train 1 epoch, save weights, then restore into fresh model.
    tf.keras.utils.set_random_seed(99)
    part_model = build_efficientnet_b0_multilabel_model(
        num_labels=4,
        input_shape=(32, 32, 3),
        dropout_rate=0.0,
        learning_rate=1e-3,
        weights=None,
    )
    part_model.fit(train_ds, epochs=1, shuffle=False, verbose=0)

    ckpt_path = tmp_path / "epoch_01.weights.h5"
    part_model.save_weights(str(ckpt_path))

    iter_after_ep1 = int(tf.keras.backend.get_value(part_model.optimizer.iterations))
    slots_after_ep1 = _adam_slot_arrays(part_model.optimizer)
    assert iter_after_ep1 > 0
    assert len(part_model.optimizer.variables) > 1

    tf.keras.utils.set_random_seed(99)
    resumed_model = build_efficientnet_b0_multilabel_model(
        num_labels=4,
        input_shape=(32, 32, 3),
        dropout_rate=0.0,
        learning_rate=1e-3,
        weights=None,
    )
    _initialize_model_and_optimizer(resumed_model, train_ds)
    resumed_model.load_weights(str(ckpt_path))

    assert int(tf.keras.backend.get_value(resumed_model.optimizer.iterations)) == iter_after_ep1
    slots_restored = _adam_slot_arrays(resumed_model.optimizer)
    assert len(slots_restored) == len(slots_after_ep1)
    for before_arr, restored_arr in zip(slots_after_ep1, slots_restored):
        assert np.allclose(before_arr, restored_arr, atol=1e-6)

    # Continue epoch 2 and verify optimizer state and predictions match uninterrupted run.
    resumed_model.fit(
        train_ds,
        epochs=2,
        initial_epoch=1,
        shuffle=False,
        verbose=0,
    )

    assert int(tf.keras.backend.get_value(resumed_model.optimizer.iterations)) == int(
        tf.keras.backend.get_value(ref_model.optimizer.iterations)
    )
    for ref_arr, res_arr in zip(
        _adam_slot_arrays(ref_model.optimizer),
        _adam_slot_arrays(resumed_model.optimizer),
    ):
        assert np.allclose(ref_arr, res_arr, atol=1e-6)

    assert np.allclose(
        ref_model.predict(x, verbose=0),
        resumed_model.predict(x, verbose=0),
        atol=1e-6,
    )

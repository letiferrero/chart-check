import pytest

tf = pytest.importorskip("tensorflow")
import numpy as np

from chart_check.model import build_efficientnet_b0_multilabel_model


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


def test_training_continuation_restores_weights_and_optimizer_state(tmp_path):
    tf.keras.utils.set_random_seed(7)

    x = np.random.default_rng(7).uniform(0.0, 255.0, size=(4, 32, 32, 3)).astype(
        np.float32
    )
    y = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )

    model_a = build_efficientnet_b0_multilabel_model(
        num_labels=4,
        input_shape=(32, 32, 3),
        dropout_rate=0.0,
        weights=None,
    )
    # Build optimizer variables before saving/restoring.
    model_a.fit(x, y, batch_size=2, epochs=1, verbose=0)

    ckpt_path = tmp_path / "ckpt.weights.h5"
    model_a.save_weights(str(ckpt_path))

    iter_before = int(tf.keras.backend.get_value(model_a.optimizer.iterations))
    assert iter_before > 0

    model_b = build_efficientnet_b0_multilabel_model(
        num_labels=4,
        input_shape=(32, 32, 3),
        dropout_rate=0.0,
        weights=None,
    )
    # Trigger optimizer variable creation on a batch before loading weights.
    model_b.fit(x[:2], y[:2], batch_size=2, epochs=1, verbose=0)
    model_b.load_weights(str(ckpt_path))

    assert np.allclose(model_a.predict(x, verbose=0), model_b.predict(x, verbose=0), atol=1e-6)
    iter_after = int(tf.keras.backend.get_value(model_b.optimizer.iterations))
    assert iter_after == iter_before

import numpy as np
import pytest

from chart_check.model import build_efficientnet_b0_multilabel_model


def test_deterministic_inference_and_bn_eval_stability():
    tf = pytest.importorskip("tensorflow")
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

    bn_layers = [
        layer
        for layer in model.layers
        if hasattr(layer, "layers")
    ]
    moving_means_before = []
    for submodel in bn_layers:
        for layer in submodel.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                moving_means_before.append(layer.moving_mean.numpy().copy())

    model.evaluate(x, y, batch_size=2, verbose=0)

    idx = 0
    for submodel in bn_layers:
        for layer in submodel.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                assert np.allclose(
                    layer.moving_mean.numpy(), moving_means_before[idx], atol=1e-7
                )
                idx += 1
            

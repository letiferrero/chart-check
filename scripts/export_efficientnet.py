"""Make EfficientNet-B0 C's single model file for the API.

EfficientNet-B0 C (ImageNet -> 10,000 shared synthetic -> 1,708 real, run
v1_seed42, results/efficientnet_b0_shared_protocol/) was trained with its
backbone inside a custom layer that forces inference mode, and its checkpoint
holds only the weights (sequential/real_adaptation/best_primary.weights.h5,
epoch 27). The API loads .keras files with safe_mode, which refuses custom
layers, so this rebuilds the same network from standard Keras layers only:

    uv run python scripts/export_efficientnet.py best_primary.weights.h5 \\
        efficientnet_b0_sequential_10k_real.keras

It stops unless the checkpoint has the SHA-256 the training recorded for the
selected model and the exported model gives exactly the training model's
logits.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np

# runs/v1_seed42/sequential/real_adaptation/COMPLETE.json: best_primary_sha256.
SELECTED_CHECKPOINT_SHA256 = "e9a103050d85f516b232259ff5a87d2a599c7d58cd09d95ab294933d2b959ec0"
NAME = "efficientnet_b0_sequential_10k_real"
SIZE = 224
CATEGORIES = 12


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def training_model():
    """The training's architecture (effnet_aligned/model.py build_model)."""
    import keras

    class InferenceModeBackbone(keras.layers.Layer):
        def __init__(self, backbone, **kwargs):
            super().__init__(**kwargs)
            self.backbone = backbone

        def build(self, input_shape):
            self.built = True

        def call(self, x):
            return self.backbone(x, training=False)

        def compute_output_shape(self, input_shape):
            return self.backbone.compute_output_shape(input_shape)

    # weights="imagenet" adds the input rescaling the training had; the
    # ImageNet values are then replaced by the checkpoint's.
    backbone = keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=(SIZE, SIZE, 3))
    image = keras.Input((SIZE, SIZE, 3), name="image")
    features = InferenceModeBackbone(backbone, name="backbone_inference_mode")(image)
    pooled = keras.layers.GlobalAveragePooling2D(name="avg_pool")(features)
    pooled = keras.layers.Dropout(0.2, name="head_dropout")(pooled)
    logits = keras.layers.Concatenate(name="logits")([
        keras.layers.Dense(1, name="binary_logit")(pooled),
        keras.layers.Dense(CATEGORIES, name="category_logits")(pooled),
    ])
    return keras.Model(image, logits, name="effnet_b0_aligned"), backbone


def serving_model():
    """The same network from standard layers only, named NAME."""
    import keras

    backbone = keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=(SIZE, SIZE, 3))
    image = keras.Input((SIZE, SIZE, 3), name="image")  # pixels 0..255
    pooled = keras.layers.GlobalAveragePooling2D(name="avg_pool")(backbone(image))
    pooled = keras.layers.Dropout(0.2, name="head_dropout")(pooled)
    logits = keras.layers.Concatenate(name="logits")([
        keras.layers.Dense(1, name="binary_logit")(pooled),
        keras.layers.Dense(CATEGORIES, name="category_logits")(pooled),
    ])
    return keras.Model(image, logits, name=NAME), backbone


def export(weights, output, expected_sha256=SELECTED_CHECKPOINT_SHA256):
    import keras

    checksum = sha256_file(weights)
    if expected_sha256 and checksum != expected_sha256:
        raise ValueError(f"{weights} has the SHA-256 {checksum}, "
                         f"not the selected checkpoint's {expected_sha256}.")

    trained, trained_backbone = training_model()
    trained.load_weights(str(weights))
    model, backbone = serving_model()
    backbone.set_weights(trained_backbone.get_weights())
    for name in ("binary_logit", "category_logits"):
        model.get_layer(name).set_weights(trained.get_layer(name).get_weights())

    batch = np.random.default_rng(0).uniform(0, 255, (4, SIZE, SIZE, 3)).astype(np.float32)
    expected = np.asarray(trained(batch, training=False))
    np.testing.assert_array_equal(np.asarray(model(batch, training=False)), expected)

    output = Path(output)
    model.save(output)
    reloaded = keras.saving.load_model(output, compile=False, safe_mode=True)
    np.testing.assert_array_equal(np.asarray(reloaded(batch, training=False)), expected)
    return sha256_file(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("weights", help="sequential/real_adaptation/best_primary.weights.h5")
    parser.add_argument("output", help="the .keras file to write")
    arguments = parser.parse_args()
    checksum = export(arguments.weights, arguments.output)
    print(f"Wrote {arguments.output}: SHA-256 {checksum}.")


if __name__ == "__main__":
    main()

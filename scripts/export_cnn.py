"""Make the CNN from scratch's single model file for the API.

The training (Drive: data-chart-check/experiments/diogo/
cnn-from-scratch-real-only) saved the architecture (model/architecture.json)
and the weights (checkpoints/best_binary.weights.h5, epoch 27) apart. This
joins them into one .keras file that the API loads directly:

    uv run python scripts/export_cnn.py architecture.json best_binary.weights.h5 \\
        cnn_from_scratch_real_only.keras

It stops unless every layer gets its weights from the file, and unless the
loaded weights have the fingerprint the training recorded for the selected
model. The Adam state the checkpoint also holds is left out.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np

# frozen_evaluation_protocol.json: model.selected_model_weights_sha256.
SELECTED_WEIGHTS_SHA256 = "bd4614e1086b11c61a1ce1254a61c4053053f431fc18192fe9c92e71cd837483"


def weights_sha256(model):
    """The training notebook's model_weights_sha256 (cell 6)."""
    digest = hashlib.sha256()
    for weight in model.weights:
        array = np.asarray(weight.numpy())
        digest.update(str(array.shape).encode("utf-8"))
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def load_layer_weights(model, path):
    """Load a Keras 3 .weights.h5 into model, layer by layer, by name.

    Keras's own load_weights leaves a layer it cannot match with random
    weights and only warns; here a missing layer or shape is an error.
    """
    import h5py

    stored = {}
    with h5py.File(path, "r") as file:
        for group in file.get("layers", {}).values():
            variables = group.get("vars")
            if variables is not None and "name" in variables.attrs:
                stored[variables.attrs["name"]] = [
                    variables[str(index)][()] for index in range(len(variables))
                ]
    for layer in model.layers:
        if not layer.weights:
            continue
        arrays = stored.get(layer.name)
        expected = [tuple(weight.shape) for weight in layer.weights]
        if arrays is None or [array.shape for array in arrays] != expected:
            raise ValueError(f"{Path(path).name} has no weights of shapes {expected} "
                             f"for the layer {layer.name}.")
        layer.set_weights(arrays)


def export(architecture, weights, output, expected_sha256=SELECTED_WEIGHTS_SHA256):
    import keras

    model = keras.models.model_from_json(Path(architecture).read_text(encoding="utf-8"))
    load_layer_weights(model, weights)
    fingerprint = weights_sha256(model)
    if expected_sha256 and fingerprint != expected_sha256:
        raise ValueError(f"The weights have the fingerprint {fingerprint}, "
                         f"not the selected model's {expected_sha256}.")

    output = Path(output)
    model.save(output)

    # The saved file must give the same model back.
    reloaded = keras.saving.load_model(output, compile=False, safe_mode=True)
    if weights_sha256(reloaded) != fingerprint:
        raise ValueError(f"{output} does not hold the same weights.")
    batch = np.random.default_rng(0).random((2, 224, 224, 3), dtype=np.float32)
    np.testing.assert_array_equal(model(batch, training=False), reloaded(batch, training=False))
    return fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("architecture", help="model/architecture.json of the training")
    parser.add_argument("weights", help="checkpoints/best_binary.weights.h5 of the training")
    parser.add_argument("output", help="the .keras file to write")
    arguments = parser.parse_args()
    fingerprint = export(arguments.architecture, arguments.weights, arguments.output)
    print(f"Wrote {arguments.output}: weights fingerprint {fingerprint} (selected model).")


if __name__ == "__main__":
    main()

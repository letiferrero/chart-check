import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.metrics import AUC, BinaryAccuracy


def build_efficientnet_b0_multilabel_model(
    num_labels: int,
    input_shape: tuple[int, int, int] = (224, 224, 3),
    dropout_rate: float = 0.2,
    learning_rate: float = 1e-3,
    threshold: float = 0.5,
    base_trainable: bool = False,
    fine_tune_last_n_layers: int = 0,
    freeze_batch_norm: bool = True,
    weights: str | None = "imagenet",
) -> tf.keras.Model:
    """Build and compile an ``EfficientNetB0`` model for multi-label issue detection.

    The model expects input pixel values in the ``0-255`` range (``float32``) without
    manual division by ``255``, because ``EfficientNetB0`` performs internal scaling.
    It uses ``sigmoid`` activations on the output layer and ``binary_crossentropy``
    so each issue label is predicted independently.

    Args:
        num_labels: Number of target issue classes (``len(ISSUE_LABELS)``).
        input_shape: Input tensor shape ``(height, width, channels)``.
        dropout_rate: Dropout probability applied after global average pooling.
        learning_rate: Learning rate passed to the ``Adam`` optimizer.
        threshold: Probability threshold used by ``BinaryAccuracy``.
        base_trainable: Whether the ``EfficientNetB0`` backbone is trainable.
        fine_tune_last_n_layers: If greater than ``0`` and ``base_trainable`` is ``True``,
            unfreeze only the last ``fine_tune_last_n_layers`` layers of the backbone;
            otherwise unfreeze all non-BN backbone layers when ``base_trainable`` is ``True``.
        freeze_batch_norm: Whether ``BatchNormalization`` layers in the backbone remain
            frozen (``trainable = False``) when fine-tuning is enabled.
        weights: Pretrained weights identifier for ``EfficientNetB0`` (e.g., ``"imagenet"``
            or ``None`` for random initialization).

    Returns:
        Compiled ``tf.keras.Model`` ready for multi-label training and evaluation.

    Raises:
        ValueError: If ``num_labels`` is less than ``1``.
    """
    if num_labels < 1:
        raise ValueError(f"num_labels must be at least 1, got {num_labels}.")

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
    # Let Keras propagate `training` naturally so evaluation/inference runs in eval mode
    x = base_model(inputs)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(
        num_labels,
        activation="sigmoid",
        name="issue_probabilities",
    )(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="efficientnet_b0_multilabel")

    metrics = [
        BinaryAccuracy(threshold=threshold, name="binary_accuracy"),
        AUC(multi_label=True, name="auc"),
    ]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=metrics,
    )
    return model

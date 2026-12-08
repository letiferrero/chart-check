import numpy as np
import tensorflow as tf

def preprocess_real_image_aligned(image):

    rgba = np.asarray(
        image.convert("RGBA"),
        dtype=np.uint8
    )

    with tf.device("/CPU:0"):

        image_tensor = tf.convert_to_tensor(rgba)

        image_tensor = tf.image.convert_image_dtype(
            image_tensor,
            tf.float32
        )

        rgb = image_tensor[:, :, :3]
        alpha = image_tensor[:, :, 3:4]

        image_tensor = (
            rgb * alpha + (1.0 - alpha)
        )

        image_tensor = tf.image.resize(
            image_tensor,
            [224, 224],
            method="bilinear",
            preserve_aspect_ratio=True,
            antialias=True
        )

        shape = tf.shape(image_tensor)

        height = shape[0]
        width = shape[1]

        pad_height = 224 - height
        pad_width = 224 - width

        image_tensor = tf.pad(
            image_tensor,
            [
                [
                    pad_height // 2,
                    pad_height - pad_height // 2
                ],
                [
                    pad_width // 2,
                    pad_width - pad_width // 2
                ],
                [0, 0]
            ],
            constant_values=1.0
        )

        image_tensor = tf.clip_by_value(
            image_tensor,
            0.0,
            1.0
        )

        image_tensor = tf.ensure_shape(
            image_tensor,
            [224, 224, 3]
        )

        result = image_tensor.numpy()

    assert result.shape == (224, 224, 3)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    assert result.min() >= 0.0
    assert result.max() <= 1.0

    return result

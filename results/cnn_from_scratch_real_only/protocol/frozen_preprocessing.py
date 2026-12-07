import numpy as np
import tensorflow as tf

IMG_HEIGHT = 224
IMG_WIDTH = 224
IMAGE_SIZE = (224, 224)
INPUT_SHAPE = (224, 224, 3)

def preprocess_real_image_aligned(image):

    rgba = np.asarray(
        image.convert("RGBA"),
        dtype=np.uint8
    )

    with tf.device("/CPU:0"):

        image = tf.convert_to_tensor(rgba)

        image = tf.image.convert_image_dtype(
            image,
            tf.float32
        )

        rgb = image[:, :, :3]
        alpha = image[:, :, 3:4]

        image = rgb * alpha + (1.0 - alpha)

        image = tf.image.resize(
            image,
            [IMG_HEIGHT, IMG_WIDTH],
            method="bilinear",
            preserve_aspect_ratio=True,
            antialias=True
        )

        shape = tf.shape(image)

        height = shape[0]
        width = shape[1]

        pad_height = IMG_HEIGHT - height
        pad_width = IMG_WIDTH - width

        image = tf.pad(
            image,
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

        image = tf.clip_by_value(
            image,
            0.0,
            1.0
        )

        image = tf.ensure_shape(
            image,
            [IMG_HEIGHT, IMG_WIDTH, 3]
        )

        result = image.numpy()

    assert result.shape == (224, 224, 3)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    assert result.min() >= 0.0
    assert result.max() <= 1.0

    return result

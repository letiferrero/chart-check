"""Shared unweighted joint objective for the aligned runs.

    total = 1.0 * binary_BCE + 1.0 * conditional_category_BCE

* binary_BCE: sigmoid BCE from the binary logit, mean over ALL images in the batch.
* conditional_category_BCE: per image, mean BCE over the 12 category logits; then mean over the
  images whose GROUND-TRUTH binary label is 1 (never the predicted label). A batch with no
  misleading image contributes exactly 0 (divide_no_nan), with zero category gradients.
* No class weights, no positive weights, no oversampling.
"""
from __future__ import annotations


def joint_loss_parts(y_true, logits):
    import tensorflow as tf
    y_true = tf.cast(y_true, tf.float32)
    logits = tf.cast(logits, tf.float32)
    binary = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true[:, 0], logits=logits[:, 0]))
    per_image = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true[:, 1:], logits=logits[:, 1:]), axis=1)
    mask = tf.cast(y_true[:, 0] > 0.5, tf.float32)
    # Clean images' category entries are multiplied by 0 -> their logits get exactly zero gradient.
    category = tf.math.divide_no_nan(tf.reduce_sum(per_image * mask), tf.reduce_sum(mask))
    return binary, category


def joint_loss(y_true, logits, binary_coef: float = 1.0, category_coef: float = 1.0):
    binary, category = joint_loss_parts(y_true, logits)
    return binary_coef * binary + category_coef * category

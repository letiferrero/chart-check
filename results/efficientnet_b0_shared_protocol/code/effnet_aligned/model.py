"""EfficientNet-B0 (ImageNet) with a binary head and a 12-way multilabel head -> 13 raw logits.

Output column 0 = binary (misleading) logit, columns 1..12 = category logits in the shared order.
No activation is applied in the model: sigmoid is applied only at evaluation time, and the loss
uses `sigmoid_cross_entropy_with_logits`. Never pass probabilities to the loss.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

BACKBONE_NAME = "efficientnetb0"
WRAPPER_NAME = "backbone_inference_mode"
HEAD_LAYERS = ("head_dropout", "binary_logit", "category_logits", "logits")
PARTIAL_PREFIXES = ("block6", "block7")
PARTIAL_EXTRA = ("top_conv",)


def _keras():
    import keras
    return keras


def _wrapper_class():
    keras = _keras()

    class InferenceModeBackbone(keras.layers.Layer):
        """Always runs the wrapped backbone with training=False.

        Keras 3 Functional models override a nested layer's construction-time `training=False`
        with the outer call's `training` value, which would switch on EfficientNet's internal
        stochastic-depth dropout during training. This wrapper's call has no `training` argument,
        so the outer value is never injected: frozen BatchNorm always uses its stored statistics,
        stochastic depth is always off, and trainable conv layers still receive gradients.
        """

        def __init__(self, backbone, **kwargs):
            super().__init__(**kwargs)
            self.backbone = backbone

        def build(self, input_shape):
            self.built = True

        def call(self, x):
            return self.backbone(x, training=False)

        def compute_output_shape(self, input_shape):
            return self.backbone.compute_output_shape(input_shape)

    return InferenceModeBackbone


def build_model(num_categories: int = 12, head_dropout: float = 0.2, weights: str = "imagenet", seed: int = 42):
    """Always builds the ImageNet variant of the architecture.

    IMPORTANT: Keras' EfficientNetB0 adds an extra input Rescaling layer (1/sqrt(ImageNet std), no
    weights) ONLY when weights="imagenet". A weights=None model is therefore a different function even
    after load_weights() restores every variable. To evaluate a checkpoint, build with the default and
    then load_weights(); the ImageNet values are simply overwritten.
    """
    if weights != "imagenet":
        raise ValueError("Build with weights='imagenet' (see docstring), then load_weights() a checkpoint.")
    keras = _keras()
    layers = keras.layers
    keras.utils.set_random_seed(seed)
    backbone = keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=(224, 224, 3))
    assert backbone.name == BACKBONE_NAME, backbone.name
    inp = keras.Input((224, 224, 3), name="image")  # float32 0..255; backbone has built-in rescaling/normalization
    feat_map = _wrapper_class()(backbone, name=WRAPPER_NAME)(inp)   # inference mode in every phase
    feat = layers.GlobalAveragePooling2D(name="avg_pool")(feat_map)
    drop = layers.Dropout(head_dropout, name="head_dropout", seed=seed)
    binary = layers.Dense(1, name="binary_logit")
    cats = layers.Dense(num_categories, name="category_logits")
    concat = layers.Concatenate(name="logits")
    x = drop(feat)
    out = concat([binary(x), cats(x)])
    model = keras.Model(inp, out, name="effnet_b0_aligned")

    # Head-only model sharing the SAME head layer objects (used for frozen-feature warm-up).
    fin = keras.Input((feat.shape[-1],), name="pooled_features")
    fx = drop(fin)
    head_model = keras.Model(fin, concat([binary(fx), cats(fx)]), name="heads_on_cached_features")
    feature_model = keras.Model(inp, feat, name="frozen_feature_extractor")
    return model, head_model, feature_model


def backbone_of(model):
    return model.get_layer(WRAPPER_NAME).backbone


def _is_bn(layer) -> bool:
    keras = _keras()
    return isinstance(layer, keras.layers.BatchNormalization)


def set_phase(model, kind: str) -> dict:
    """Apply a phase's trainability. BatchNorm stays frozen (affine params + moving stats) always."""
    bb = backbone_of(model)
    if kind == "head_warmup":
        bb.trainable = False
    elif kind == "partial_finetune":
        bb.trainable = True
        for layer in bb.layers:
            unfreeze = (layer.name.startswith(PARTIAL_PREFIXES) or layer.name in PARTIAL_EXTRA) and not _is_bn(layer)
            layer.trainable = unfreeze
    elif kind == "inference":
        bb.trainable = False
    else:
        raise ValueError(kind)
    for name in ("binary_logit", "category_logits"):
        model.get_layer(name).trainable = kind != "inference"
    for layer in bb.layers:
        if _is_bn(layer):
            layer.trainable = False
    return describe(model, kind)


def describe(model, kind: str = "") -> dict:
    """Counts computed from the actual model (not copied from any other implementation)."""
    bb = backbone_of(model)
    count = lambda ws: int(sum(np.prod(w.shape) for w in ws))
    trainable_layers = []
    if bb.trainable:
        trainable_layers = [l.name for l in bb.layers if l.trainable and l.trainable_weights]
    head_names = [n for n in ("binary_logit", "category_logits") if model.get_layer(n).trainable]
    bn_layers = [l for l in bb.layers if _is_bn(l)]
    bn_moving = count([w for l in bn_layers for w in l.non_trainable_weights if "moving" in w.path or "moving" in w.name])
    bn_affine = count([w for l in bn_layers for w in l.weights if ("gamma" in w.name or "beta" in w.name)])
    blocks = sorted({n.split("_")[0][:6] for n in trainable_layers if n.startswith("block")})
    return {
        "phase_kind": kind,
        "total_params": count(model.weights),
        "trainable_params": count(model.trainable_weights),
        "non_trainable_params": count(model.non_trainable_weights),
        "frozen_params_excluding_bn_moving_stats": count(model.non_trainable_weights) - bn_moving,
        "bn_moving_statistics_values": bn_moving,
        "bn_affine_params": bn_affine,
        "bn_layers": len(bn_layers),
        "bn_trainable_layers": sum(l.trainable for l in bn_layers) if bb.trainable else 0,
        "backbone_trainable_layer_names": trainable_layers,
        "backbone_trainable_block_groups": blocks + (["top_conv"] if "top_conv" in trainable_layers else []),
        "head_trainable_layers": head_names,
        "backbone_call_mode": "training=False (inference) in all phases",
        "input_shape": [None, 224, 224, 3],
        "output_shape": list(model.output.shape),
        "output_semantics": "13 raw logits: [binary, 12 categories in shared order]",
    }


def imagenet_weights_identity() -> dict:
    """Hash of the Keras ImageNet notop weights file actually used (downloaded by keras)."""
    p = Path.home() / ".keras" / "models" / "efficientnetb0_notop.h5"
    if not p.exists():
        return {"path": str(p), "sha256": None}
    return {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def bn_state_snapshot(model) -> dict:
    return {w.path: np.array(w.numpy()) for l in backbone_of(model).layers if _is_bn(l) for w in l.weights}

"""Short controlled checks. None of them runs a training epoch, and all use DISPOSABLE models, so the
official ImageNet starting weights / BatchNorm state used by the experiments are never touched."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np

from . import metrics as M
from .losses import joint_loss_parts
from .model import backbone_of, bn_state_snapshot, build_model, set_phase
from .preprocessing import prepare_image


def _ok(results, name, cond, detail=""):
    results.append({"check": name, "passed": bool(cond), "detail": str(detail)})
    if not cond:
        raise AssertionError(f"{name}: {detail}")


# ------------------------------------------------------------------------------------------------
def loss_checks():
    import tensorflow as tf
    r = []
    ln2 = float(np.log(2))
    y = np.array([[1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                  [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]], np.float32)
    b, c = joint_loss_parts(y, np.zeros((3, 13), np.float32))
    _ok(r, "zero logits mixed batch: binary BCE = ln 2", abs(float(b) - ln2) < 1e-6, float(b))
    _ok(r, "zero logits mixed batch: category BCE = ln 2", abs(float(c) - ln2) < 1e-6, float(c))
    clean = np.zeros((4, 13), np.float32)
    b, c = joint_loss_parts(clean, np.random.default_rng(0).normal(size=(4, 13)).astype(np.float32) * 5)
    _ok(r, "all-clean batch: category loss exactly 0", float(c) == 0.0, float(c))
    _ok(r, "all-clean batch: binary loss finite", np.isfinite(float(b)))
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(3, 13)).astype(np.float32)
    l2 = logits.copy(); l2[1, 1:] += rng.normal(size=12).astype(np.float32) * 50   # row 1 is clean
    _, c1 = joint_loss_parts(y, logits); _, c2 = joint_loss_parts(y, l2)
    _ok(r, "changing clean-image category logits leaves category loss unchanged", abs(float(c1) - float(c2)) < 1e-6, (float(c1), float(c2)))
    v = tf.Variable(logits)
    with tf.GradientTape() as t:
        b, c = joint_loss_parts(y, v)
    g = t.gradient(c, v).numpy()
    _ok(r, "category gradients are zero for clean images", np.all(g[1, 1:] == 0) and np.all(g[:, 0] == 0), g[1])
    _ok(r, "category gradients non-zero for misleading images", np.abs(g[[0, 2], 1:]).sum() > 0)
    v2 = tf.Variable(np.random.default_rng(2).normal(size=(4, 13)).astype(np.float32))
    with tf.GradientTape() as t:
        b, c = joint_loss_parts(clean, v2)
        tot = b + c
    g2 = t.gradient(tot, v2).numpy()
    _ok(r, "all-clean batch: gradients finite, category grads zero", np.isfinite(g2).all() and np.all(g2[:, 1:] == 0))
    big = np.full((3, 13), 1e4, np.float32)
    b, c = joint_loss_parts(y, big)
    _ok(r, "extreme logits: losses finite (stable BCE from logits)", np.isfinite(float(b)) and np.isfinite(float(c)))
    # reference: masked mean equals manual numpy computation
    p = M.sigmoid(logits)
    bce = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    ref_c = bce[[0, 2], 1:].mean(axis=1).mean()
    _, c = joint_loss_parts(y, logits)
    _ok(r, "category term = mean over 12 then over true-misleading images (numpy reference)", abs(float(c) - ref_c) < 1e-5, (float(c), ref_c))
    return r


# ------------------------------------------------------------------------------------------------
def metric_checks():
    r = []
    cats = [f"c{i}" for i in range(12)]
    #          bin  c0 c1 c2 ...
    y = np.zeros((6, 13)); s = np.zeros((6, 13))
    y[0, [0, 1]] = 1; s[0, 0] = .9; s[0, 1] = .8                       # detected, correct single label
    y[1, [0, 2, 3]] = 1; s[1, 0] = .2; s[1, 2] = .9; s[1, 3] = .7      # BINARY MISS, two-label image ranked correctly
    y[2, [0, 4, 5]] = 1; s[2, 0] = .8; s[2, 4] = .6; s[2, 6] = .7      # two labels, only one in top-2
    y[3, [0, 7]] = 1; s[3, 0] = .7; s[3, 1:] = .3                      # all category scores TIED -> label order
    s[4, 0] = .6                                                         # clean, false positive
    s[5, 0] = .1                                                         # clean, true negative
    rep = M.evaluate(y, s, cats)
    b = rep["binary"]
    _ok(r, "binary confusion matrix", b["confusion_matrix"] == [[1, 1], [1, 3]], b["confusion_matrix"])
    f1_pos = 2 * 3 / (2 * 3 + 1 + 1); f1_neg = 2 * 1 / (2 * 1 + 1 + 1)
    _ok(r, "binary macro-F1 = mean(F1 class0, F1 class1)", abs(b["macro_f1"] - (f1_pos + f1_neg) / 2) < 1e-12, b["macro_f1"])
    _ok(r, "macro recall == balanced accuracy", abs(b["macro_recall"] - b["balanced_accuracy"]) < 1e-12)
    rk = {x["metric"]: x for x in rep["ranking_conditional"]}
    _ok(r, "hit1 denominator = all true-misleading images", rk["hit1"]["denominator"] == 4)
    top3 = int(np.argsort(-s[3, 1:], kind="stable")[0])
    _ok(r, "ties broken in shared label order (all-tied image -> top-1 = first category)", top3 == 0, top3)
    _ok(r, "hit1 numerator", rk["hit1"]["numerator"] == 2, rk["hit1"])   # img0 yes, img1 yes, img2 no (c6 top), img3 no (tie->c0)
    _ok(r, "two-label subset size", rk["hit2_any_two_labels"]["eligible_images"] == 2)
    _ok(r, "Both@2 on exactly-two-label images", rk["both_at2_two_labels"]["numerator"] == 1, rk["both_at2_two_labels"])
    _ok(r, "Recall@2 = recovered / (2 x eligible)", rk["recall_at2_two_labels"]["numerator"] == 3 and rk["recall_at2_two_labels"]["denominator"] == 4)
    pk = {x["metric"]: x for x in rep["ranking_pipeline"]}
    _ok(r, "pipeline hit1: binary miss counts as failure, same denominator", pk["hit1"]["numerator"] == 1 and pk["hit1"]["denominator"] == 4, pk["hit1"])
    _ok(r, "pipeline Both@2: binary-miss image fails", pk["both_at2_two_labels"]["numerator"] == 0)
    y2 = y.copy(); s2 = s.copy(); y2[1, 3] = 0; y2[2, 5] = 0
    rep2 = M.evaluate(y2, s2, cats)
    rk2 = {x["metric"]: x for x in rep2["ranking_conditional"]}
    _ok(r, "empty two-label subset -> unavailable (None), not 0", rk2["both_at2_two_labels"]["rate"] is None and rk2["hit2_any_two_labels"]["eligible_images"] == 0)
    cc = rep["categories_conditional"]
    _ok(r, "conditional population = true misleading images only", cc["images"] == 4)
    _ok(r, "pipeline population = all images", rep["categories_pipeline"]["images"] == 6)
    unavailable_auc = cc["ROC_AUC_unavailable_categories"]
    _ok(r, "AUC unavailable for categories without positives", "c11" in unavailable_auc, unavailable_auc)
    tie = np.argsort(-np.full((1, 12), .3), axis=1, kind="stable")[0, 0]
    _ok(r, "stable sort places index 0 first on ties", tie == 0)
    try:
        M.evaluate(y, s * 10, cats); bad = False
    except AssertionError:
        bad = True
    _ok(r, "evaluator rejects non-probability scores (guards against double/no sigmoid)", bad)
    return r


# ------------------------------------------------------------------------------------------------
def reference_prepare_image(image, size=(224, 224)):
    """Verbatim logic of chart_check.preprocessing.prepare_image (repository master)."""
    from PIL import Image, ImageOps
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, "white")
    rgb = Image.alpha_composite(background, rgba).convert("RGB")
    return ImageOps.pad(rgb, size, method=Image.Resampling.LANCZOS, color="white")


def preprocessing_checks():
    from PIL import Image
    r = []
    im = Image.new("RGBA", (400, 160), (0, 0, 0, 0))                  # fully transparent, non-square
    for x in range(100, 300):
        for yy in range(40, 120):
            im.putpixel((x, yy), (200, 30, 30, 255))
    a = prepare_image(im)
    ref = np.asarray(reference_prepare_image(im))
    _ok(r, "output shape/dtype 224x224x3 uint8", a.shape == (224, 224, 3) and a.dtype == np.uint8)
    _ok(r, "identical to repository prepare_image", np.array_equal(a, ref))
    _ok(r, "transparent area composited to white (not black)", (a[112, 5] == 255).all(), a[112, 5])
    _ok(r, "aspect preserved: letterbox rows are white", (a[:40] == 255).all() and (a[-40:] == 255).all())
    _ok(r, "chart content preserved (red centre)", a[112, 112, 0] > 150 and a[112, 112, 1] < 80, a[112, 112])
    _ok(r, "deterministic", np.array_equal(a, prepare_image(im)))
    p = im.convert("P")
    _ok(r, "palette image handled", prepare_image(p).shape == (224, 224, 3))
    _ok(r, "values stay 0..255 (no /255; Keras EfficientNet rescales internally)", a.max() > 1)
    return r


# ------------------------------------------------------------------------------------------------
def model_checks(log=print):
    """Disposable model: trainability, frozen BN, stochastic depth off, heads train, save/restore."""
    import keras
    import tensorflow as tf
    r = []
    model, head_model, feature_model = build_model(weights="imagenet", seed=123)    # disposable
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, size=(8, 224, 224, 3)).astype(np.float32)
    y = np.zeros((8, 13), np.float32); y[:4, 0] = 1; y[np.arange(4), 1 + np.arange(4)] = 1
    out = model(x, training=False).numpy()
    _ok(r, "output = 13 raw logits", out.shape == (8, 13))
    f1 = feature_model(x, training=True).numpy(); f2 = feature_model(x, training=True).numpy()
    _ok(r, "backbone deterministic even when called with training=True (stochastic depth off, BN frozen)", np.allclose(f1, f2))
    descs = {}
    for kind in ("head_warmup", "partial_finetune"):
        d = set_phase(model, kind); descs[kind] = d
        bn0 = bn_state_snapshot(model)
        bb0 = {w.path: w.numpy().copy() for w in backbone_of(model).weights}
        head0 = model.get_layer("category_logits").kernel.numpy().copy()
        net = model
        opt = keras.optimizers.Adam(1e-3)
        with tf.GradientTape() as t:
            b, c = joint_loss_parts(y, net(x, training=True))
            loss = b + c
        gr = t.gradient(loss, net.trainable_variables)
        opt.apply_gradients(zip(gr, net.trainable_variables))
        bn1 = bn_state_snapshot(model)
        _ok(r, f"[{kind}] BatchNorm moving stats AND gamma/beta unchanged after a train step", all(np.array_equal(bn0[k], bn1[k]) for k in bn0))
        _ok(r, f"[{kind}] heads updated", not np.array_equal(head0, model.get_layer("category_logits").kernel.numpy()))
        changed = [k for k, w in ((w.path, w) for w in backbone_of(model).weights) if not np.array_equal(bb0[k], w.numpy())]
        if kind == "head_warmup":
            _ok(r, "[head_warmup] backbone weights unchanged", not changed, changed[:3])
            _ok(r, "[head_warmup] trainable params = heads only (1280*13+13)", d["trainable_params"] == 1280 * 13 + 13, d["trainable_params"])
        else:
            bad = [k for k in changed if not (k.split("/")[-2].startswith(("block6", "block7", "top_conv")))]
            _ok(r, "[partial_finetune] only block6*/block7*/top_conv backbone weights changed", changed and not bad, bad[:3])
            _ok(r, "[partial_finetune] no BN layer in trainable list", not any("_bn" in n or n.endswith("bn") for n in d["backbone_trainable_layer_names"]))
        _ok(r, f"[{kind}] gradients finite", all(np.isfinite(g.numpy()).all() for g in gr if g is not None))
    # head-only model shares the full model's head layers
    set_phase(model, "head_warmup")
    feats = feature_model(x, training=False).numpy()
    _ok(r, "head model on cached features == full model (inference)", np.allclose(head_model(feats, training=False).numpy(), model(x, training=False).numpy(), atol=1e-4))
    # save / restore
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.weights.h5"
        model.save_weights(str(p))
        m2, _, _ = build_model(weights="imagenet", seed=999)
        m2.load_weights(str(p))
        _ok(r, "save_weights / load_weights round trip gives identical logits", np.allclose(m2(x, training=False).numpy(), model(x, training=False).numpy(), atol=1e-5))
        from .train import _restore_optimizer, _save_optimizer
        set_phase(model, "partial_finetune")
        opt = keras.optimizers.Adam(1e-5); opt.build(model.trainable_variables)
        opt.apply_gradients(zip([tf.ones_like(v) * 1e-3 for v in model.trainable_variables], model.trainable_variables))
        paths = _save_optimizer(opt, Path(d) / "o.npz")
        opt2 = keras.optimizers.Adam(1e-5)
        _restore_optimizer(opt2, model.trainable_variables, Path(d) / "o.npz", paths)
        _ok(r, "optimizer state (moments, iterations) round trip", all(np.array_equal(a.numpy(), b.numpy()) for a, b in zip(opt.variables, opt2.variables)))
    return r, descs


def smoke_and_timing(ws, n_batches=6, batch_size=32, log=print):
    """One small forward/backward per phase kind on REAL protocol images + ordered validation smoke.
    Uses a disposable model. Returns measured per-image times for an approximate epoch estimate."""
    import keras
    import tensorflow as tf
    from .train import predict_logits
    r = []
    model, head_model, feature_model = build_model(weights="imagenet", seed=7)
    imgs = ws.images("real_validation")
    y = ws.protocol["real_validation"].targets
    timings = {}
    for kind in ("partial_finetune",):
        set_phase(model, kind)
        opt = keras.optimizers.Adam(1e-5)
        tv = model.trainable_variables

        @tf.function(reduce_retracing=True)
        def step(xb, yb):
            with tf.GradientTape() as t:
                b, c = joint_loss_parts(yb, model(tf.cast(xb, tf.float32), training=True))
                loss = b + c                      # must be formed INSIDE the tape
            g = t.gradient(loss, tv); opt.apply_gradients(zip(g, tv)); return loss
        step(np.asarray(imgs[:batch_size]), y[:batch_size])                    # trace
        t0 = time.time()
        for i in range(n_batches):
            sl = slice((i * batch_size) % 300, (i * batch_size) % 300 + batch_size)
            loss = float(step(np.asarray(imgs[sl]), y[sl]))
        timings[f"{kind}_train_seconds_per_image"] = (time.time() - t0) / (n_batches * batch_size)
        _ok(r, f"smoke {kind}: forward/backward finite", np.isfinite(loss), loss)
    t0 = time.time()
    l1 = predict_logits(model, imgs)
    timings["inference_seconds_per_image"] = (time.time() - t0) / len(imgs)
    l2 = predict_logits(model, imgs)
    _ok(r, "ordered validation smoke: 395 rows, deterministic, finite", l1.shape == (395, 13) and np.allclose(l1, l2))
    rep = M.evaluate(y, M.sigmoid(l1), ws.protocol.categories)
    _ok(r, "evaluator runs on smoke predictions", 0 <= rep["binary"]["macro_f1"] <= 1)
    set_phase(model, "head_warmup")
    feats = np.random.default_rng(0).normal(size=(10000, 1280)).astype(np.float32)
    opt = keras.optimizers.Adam(1e-3); tv = head_model.trainable_variables

    @tf.function(reduce_retracing=True)
    def hstep(xb, yb):
        with tf.GradientTape() as t:
            b, c = joint_loss_parts(yb, head_model(xb, training=True))
            loss = b + c
        g = t.gradient(loss, tv); opt.apply_gradients(zip(g, tv)); return loss
    ys = np.zeros((32, 13), np.float32)
    hstep(feats[:32], ys)
    t0 = time.time()
    for i in range(0, 10000, 32):
        hstep(feats[i:i + 32], np.zeros((len(feats[i:i + 32]), 13), np.float32))
    timings["head_warmup_seconds_per_epoch_10k_features"] = time.time() - t0
    return r, timings, model

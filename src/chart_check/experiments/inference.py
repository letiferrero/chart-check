"""Load the nine selected checkpoints and run them on real charts.

Each family keeps its own preprocessing, exactly as in its training:

- CNN from scratch: white background, resized to fit 224x224 (TensorFlow,
  bilinear, antialiased, aspect kept), centred on white, pixels 0..1;
- EfficientNet-B0: white background, padded to 224x224 with Pillow (Lanczos),
  pixels 0..255 (the network rescales them itself);
- SigLIP: white background, then the official SigLIP processor (384x384); the
  frozen first 10 blocks run in float32 and their output is rounded to float16,
  as the training cached it.

Every model returns 13 probabilities per image: misleading, then 12 categories.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .registry import MODELS, REPO, fetch

# The export scripts (scripts/export_*.py) rebuild the training-time networks.
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

SIGLIP_ID = "google/siglip-base-patch16-384"
SIGLIP_REVISION = "41aec1c83b32e0a6fca20ad88ba058aa5b5ea394"


def white_rgb(image):
    rgba = image.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")


# ---- preprocessing ------------------------------------------------------------------

def prepare_cnn(image):
    from chart_check.api.cnn import prepare
    return prepare(image)                                   # (224, 224, 3) float32 in [0, 1]


def prepare_efficientnet(image):
    from chart_check.preprocessing import prepare_image
    return np.asarray(prepare_image(image), dtype=np.float32)   # (224, 224, 3) in [0, 255]


def prepare_siglip(image, processor):
    return processor(images=[white_rgb(image)], return_tensors="pt")["pixel_values"][0]


# ---- loaders --------------------------------------------------------------------------

def cnn_architecture(path):
    """The CNN's saved architecture, without the training settings (loss, optimizer) it also records."""
    import keras
    config = json.loads(fetch(path).read_text())
    config.pop("compile_config", None)
    return keras.models.model_from_json(json.dumps(config))


class _Keras:
    def __init__(self, model, prepare):
        self.model, self.prepare = model, prepare

    def predict(self, images, batch_size=32):
        out = []
        for start in range(0, len(images), batch_size):
            batch = np.stack([self.prepare(i) for i in images[start:start + batch_size]])
            out.append(np.asarray(self.model(batch, training=False), dtype=np.float64))
        logits = np.concatenate(out)
        return 1 / (1 + np.exp(-logits))


class _Siglip:
    def __init__(self, base, tail, processor):
        self.base, self.tail, self.processor = base, tail, processor

    def predict(self, images, batch_size=8):
        import torch
        out = []
        for start in range(0, len(images), batch_size):
            pixels = torch.stack([prepare_siglip(i, self.processor) for i in images[start:start + batch_size]])
            with torch.inference_mode():
                hidden = self.base.embeddings(pixels)
                for block in self.base.encoder.layers[:-2]:
                    output = block(hidden, attention_mask=None)
                    hidden = output[0] if isinstance(output, tuple) else output
                logits = self.tail(hidden.half().float())
            out.append(torch.sigmoid(logits.double()).numpy())
        return np.concatenate(out)


def load(key, weights=None):
    """The selected checkpoint of one model (downloaded and SHA-256 checked).

    weights: a local checkpoint of the same kind (e.g. from a re-training) to load instead.
    """
    model = MODELS[key]
    recorded = weights is None
    if recorded:
        weights = fetch(model.checkpoint, model.checkpoint_sha256)
    weights = Path(weights)
    if model.family == "cnn":
        import keras
        if weights.suffix == ".keras":
            network = keras.saving.load_model(weights, compile=False, safe_mode=True)
        else:
            from export_cnn import load_layer_weights
            network = cnn_architecture(MODELS["cnn_A"].extra["architecture"])
            load_layer_weights(network, weights)
        return _Keras(network, prepare_cnn)
    if model.family == "efficientnet":
        from export_efficientnet import training_model
        network, _ = training_model()
        network.load_weights(weights)
        return _Keras(network, prepare_efficientnet)
    import torch
    from transformers import AutoImageProcessor, SiglipVisionModel
    from chart_check.api.siglip import make_tail
    # weights_only=False only for local re-runs: their checkpoints also hold the run's config.
    saved = torch.load(weights, map_location="cpu", weights_only=recorded)
    if recorded:
        handoff = json.loads(fetch(model.extra["handoff"]).read_text())
        if saved["epoch"] != handoff["selected_epoch"] or saved["epoch"] != model.selected_epoch:
            raise ValueError(f"{key}: checkpoint epoch {saved['epoch']} is not the selected one")
    base = SiglipVisionModel.from_pretrained(SIGLIP_ID, revision=SIGLIP_REVISION,
                                             attn_implementation="eager").float().eval()
    tail = make_tail(base)
    tail.load_state_dict(saved["model_state_dict"], strict=True)
    tail.float().eval()
    base.requires_grad_(False)
    tail.requires_grad_(False)
    processor = AutoImageProcessor.from_pretrained(SIGLIP_ID, revision=SIGLIP_REVISION)
    return _Siglip(base, tail, processor)


def saved_predictions(key, split="test"):
    """The recorded predictions: dict with image_ids, targets, probabilities (n x 13)."""
    model = MODELS[key]
    path = model.test_predictions if split == "test" else model.validation_predictions
    if path is None:
        return None
    data = np.load(fetch(path), allow_pickle=False)
    return {"image_ids": data["image_ids"].astype(str), "targets": data["targets"].astype(np.float32),
            "probabilities": data["probabilities"].astype(np.float64)}


def compare(key, image_ids, images):
    """Re-run one model on the given images and compare with its saved test predictions."""
    saved = saved_predictions(key)
    index = {i: n for n, i in enumerate(saved["image_ids"])}
    rows = [index[i] for i in image_ids]
    fresh = load(key).predict(images)
    old = saved["probabilities"][rows]
    return {"model": key, "images": len(rows),
            "max |difference|": float(np.abs(fresh - old).max()),
            "same decisions (binary)": float(((fresh[:, 0] >= .5) == (old[:, 0] >= .5)).mean()),
            "same decisions (categories)": float(((fresh[:, 1:] >= .5) == (old[:, 1:] >= .5)).mean())}

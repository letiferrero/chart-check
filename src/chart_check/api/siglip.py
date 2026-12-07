"""Inference for the sequential 10k-synthetic → real SigLIP checkpoint.

Only the pinned public base and the trained tail are needed. No training data,
optimizer state or GPU is required. Prefix quantization reproduces training.
"""
from pathlib import Path

from PIL import Image

from chart_check.preprocessing import ISSUE_LABELS

FORMAT = "chart-check-siglip-tail-v1"
MODEL_ID = "google/siglip-base-patch16-384"
REVISION = "41aec1c83b32e0a6fca20ad88ba058aa5b5ea394"


def make_tail(base):
    import torch
    from torch import nn

    class Tail(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList(list(base.encoder.layers[-2:]))
            self.norm = base.post_layernorm
            self.pooler = base.head
            self.heads = nn.Sequential(nn.Dropout(0.1), nn.Linear(768, 13))

        def forward(self, hidden):
            for block in self.blocks:
                output = block(hidden, attention_mask=None)
                hidden = output[0] if isinstance(output, tuple) else output
            return self.heads(self.pooler(self.norm(hidden)))

    return Tail()


def validate_metadata(payload):
    expected = {
        "format": FORMAT,
        "model_id": MODEL_ID,
        "revision": REVISION,
        "category_order": list(ISSUE_LABELS),
        "stage": "real_adaptation",
        "selection": "binary_macro_f1",
        "threshold": 0.5,
        "prefix_storage_dtype": "float16",
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"Unsupported SigLIP metadata: {key}")


class SiglipChartModel:
    def __init__(self, path, payload=None):
        import torch
        from transformers import AutoImageProcessor, SiglipVisionModel

        path = Path(path)
        if payload is None:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        validate_metadata(payload)
        self.version = path.stem
        self.processor = AutoImageProcessor.from_pretrained(
            MODEL_ID, revision=REVISION,
        )
        self.base = SiglipVisionModel.from_pretrained(
            MODEL_ID, revision=REVISION, attn_implementation="eager",
        ).float().eval()
        self.tail = make_tail(self.base)
        self.tail.load_state_dict(payload["model_state_dict"], strict=True)
        self.tail.float().eval()
        self.base.requires_grad_(False)
        self.tail.requires_grad_(False)

    def prefix(self, image):
        """Frozen prefix tokens (embeddings + blocks 0-9) in float32.

        Split out of predict() so the chart gate can reuse them: these blocks
        keep the original weights of the pinned base (see chart_check.gate.embed).
        """
        import torch

        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        rgb = Image.alpha_composite(white, rgba).convert("RGB")
        batch = self.processor(images=[rgb], return_tensors="pt")
        with torch.inference_mode():
            hidden = self.base.embeddings(batch["pixel_values"])
            for block in self.base.encoder.layers[:-2]:
                output = block(hidden, attention_mask=None)
                hidden = output[0] if isinstance(output, tuple) else output
        return hidden

    def predict_from_prefix(self, hidden):
        """Binary score and 12 category scores from prefix() tokens."""
        import torch

        with torch.inference_mode():
            # Training cached the frozen prefix in float16, then loaded float32.
            logits = self.tail(hidden.half().float())
            probabilities = torch.sigmoid(logits)[0].cpu().numpy()
        if probabilities.shape != (13,) or not torch.isfinite(logits).all():
            raise ValueError("Invalid SigLIP inference output")
        return float(probabilities[0]), probabilities[1:].tolist()

    def predict(self, image):
        return self.predict_from_prefix(self.prefix(image))

    def response(self, image, hidden=None):
        """API response; hidden = prefix() tokens already computed (by the chart gate)."""
        from chart_check.api.predictor import EXPLANATIONS, build_response

        if hidden is None:
            binary_score, scores = self.predict(image)
        else:
            binary_score, scores = self.predict_from_prefix(hidden)
        result = build_response(scores, self.version)
        positive = binary_score >= 0.5
        result.update(binary_score=binary_score, is_misleading=positive,
                      category_score_type="conditional_on_misleading")
        ranked = sorted(range(12), key=lambda index: scores[index], reverse=True)
        result["top_categories"] = (
            [result["issue_scores"][index] for index in ranked[:2]] if positive else []
        )
        # Apply the threshold before display rounding, as in evaluation.
        result["warnings"] = [
            {**result["issue_scores"][index],
             "explanation": EXPLANATIONS[ISSUE_LABELS[index]]}
            for index in ranked if positive and scores[index] >= 0.5
        ]
        return result

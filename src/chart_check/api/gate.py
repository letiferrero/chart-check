"""The chart gate in the API: is the upload a chart, before a model classifies it?

Turned on by the CHART_GATE_PATH environment variable: a local gate.npz, a
gs://bucket/.../gate.npz address, or a public https:// link such as
https://storage.googleapis.com/charts_models/gate/gate.npz. Without it the
gate is off and the API answers exactly as before.

When the classifier is the SigLIP model, the gate does not run its own full
SigLIP pass: the classifier's frozen prefix (patch embeddings + blocks 0-9)
is computed once and both use it; the gate only adds the original blocks
10-11 and pooling head. For other classifiers (EfficientNet), the gate runs
the full frozen SigLIP tower. Training and the threshold rule: docs/gate.md.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from chart_check.api.model_store import DEFAULT_CACHE_DIR, download, fetch_url
from chart_check.api.predictor import predict_response
from chart_check.gate.embed import FrozenSiglipEmbedder
from chart_check.gate.model import ChartGate

logger = logging.getLogger(__name__)

NOT_A_CHART_MESSAGE = (
    "This doesn't look like a chart. Chart Check only analyses charts "
    "(bar, line, pie, scatter, maps...): please upload a chart image."
)
GATE_DISCLAIMER = (
    "Experimental chart gate: it can mistake a chart for something else. If this is "
    "a chart, try a screenshot or a tighter crop of the chart alone."
)


def local_copy(location: str, cache_dir: str | Path | None = None) -> Path:
    """Return a local path for a gate file given as a path, gs:// or https:// address.

    Remote files are downloaded into the models cache the same way models are
    (model_store.download / fetch_url: complete files only, re-checked by
    generation or ETag).

    Args:
        location: A path, gs://bucket/path/gate.npz or https://.../gate.npz.
        cache_dir: The cache folder; None uses MODELS_CACHE_DIR or models/cache.

    Returns:
        The local file.
    """
    cache = Path(cache_dir or os.environ.get("MODELS_CACHE_DIR") or DEFAULT_CACHE_DIR)
    if location.startswith(("https://", "http://")):
        return fetch_url(location, cache)
    if location.startswith("gs://"):
        bucket, _, path = location[len("gs://"):].partition("/")
        return download(bucket, path, cache)
    return Path(location)


class GateRuntime:
    """A trained chart gate and the frozen SigLIP embedder, ready for requests."""

    def __init__(self, gate: ChartGate, embedder: FrozenSiglipEmbedder, location: str = "") -> None:
        """Wrap a loaded gate.

        Args:
            gate: The trained head and its threshold.
            embedder: The frozen SigLIP base (original weights).
            location: Where the gate came from, for logs.
        """
        self.gate = gate
        self.embedder = embedder
        self.location = location

    @classmethod
    def from_location(cls, location: str, cache_dir: str | Path | None = None,
                      embedder: FrozenSiglipEmbedder | None = None) -> GateRuntime:
        """Load the gate file and the pinned SigLIP base (once per process).

        Args:
            location: See local_copy.
            cache_dir: See local_copy.
            embedder: An embedder to reuse (tests); None loads the pinned base on CPU.

        Returns:
            The runtime.
        """
        gate = ChartGate.load(local_copy(location, cache_dir))
        return cls(gate, embedder or FrozenSiglipEmbedder(device="cpu", batch_size=1), location)

    @property
    def version(self) -> str:
        """The gate's version, sent in responses."""
        return self.gate.version

    @property
    def threshold(self) -> float:
        """Uploads scoring below it are rejected."""
        return self.gate.threshold

    def embed(self, image: Image.Image) -> np.ndarray:
        """Full frozen SigLIP pass: one 768-d vector (1, 768)."""
        return self.embedder.embed([image])

    def embed_from_prefix(self, prefix_tokens: Any) -> np.ndarray:
        """The same vector from the classifier's prefix tokens (blocks 0-9 already run)."""
        return self.embedder.embed_from_prefix(prefix_tokens)

    def score(self, image: Image.Image) -> float:
        """Chart score of a picture, with a full pass."""
        return float(self.gate.scores(self.embed(image))[0])

    def score_from_prefix(self, prefix_tokens: Any) -> float:
        """Chart score from the classifier's prefix tokens."""
        return float(self.gate.scores(self.embed_from_prefix(prefix_tokens))[0])

    @staticmethod
    def shares_prefix_with(model: Any) -> bool:
        """True when the classifier is the SigLIP model on the same pinned base.

        Its frozen prefix then equals the gate's, so it is computed once.
        """
        from chart_check.api.siglip import SiglipChartModel

        return isinstance(model, SiglipChartModel) and callable(getattr(model, "prefix", None))

    def not_chart_response(self, model: Any, score: float) -> dict[str, Any]:
        """The response for an upload the gate rejected: no issue scores at all."""
        return {
            "model_version": model.version,
            "is_mock": False,
            "issue_scores": [],
            "warnings": [],
            "disclaimer": GATE_DISCLAIMER,
            "is_chart": False,
            "chart_score": round(score, 4),
            "gate_version": self.version,
            "message": NOT_A_CHART_MESSAGE,
        }

    def respond(self, model: Any, image: Image.Image,
                predict: Callable[[Any, Image.Image], dict[str, Any]] = predict_response) -> dict[str, Any]:
        """Run the gate, then the classifier only when the upload is a chart.

        Args:
            model: The classifier chosen for the request.
            image: The decoded upload.
            predict: How the classifier answers without the gate.

        Returns:
            The classifier's response plus is_chart / chart_score / gate_version,
            or the not-a-chart response.
        """
        hidden = None
        try:
            if self.shares_prefix_with(model):
                # One prefix pass serves both the gate and the SigLIP classifier.
                hidden = model.prefix(image)
                score = self.score_from_prefix(hidden)
            else:
                score = self.score(image)
        except Exception:
            # The gate is a filter, not the product: if it breaks, classify anyway.
            logger.exception("Chart gate failed; classifying without it.")
            return predict(model, image)

        # The decision uses the unrounded score, as in evaluation.
        if score < self.threshold:
            return self.not_chart_response(model, score)
        result = model.response(image, hidden=hidden) if hidden is not None else predict(model, image)
        result.update(is_chart=True, chart_score=round(score, 4), gate_version=self.version)
        return result


@lru_cache(maxsize=1)
def get_gate() -> GateRuntime | None:
    """The gate named by CHART_GATE_PATH, loaded once; None when the gate is off.

    A wrong path or link raises (and is not cached), so the API refuses to
    start instead of silently running without the gate.
    """
    location = os.environ.get("CHART_GATE_PATH", "").strip()
    if not location:
        return None
    return GateRuntime.from_location(location)

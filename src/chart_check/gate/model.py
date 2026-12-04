"""The chart gate's decision: a trained head (ChartGate) and a zero-shot baseline.

ChartGate (rung 1) is a logistic regression on L2-normalised SigLIP
embeddings: score = sigmoid(w . x / |x| + b). Its threshold is set on the
validation split so that at most a target share of real charts (1 % by
default) is rejected; the test split is only for the report.

ZeroShotGate (rung 0) needs no training: it compares the picture's
embedding with SigLIP text prompts ("a chart", "a photo", ...). It shows how
much the trained head adds.

A trained gate is two small files:
    gate.npz   the weights and the metadata (all the API needs)
    gate.json  the same metadata, readable
Serving needs numpy only; scikit-learn is used to fit (dependency group "gate").
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from chart_check.api.siglip import MODEL_ID, REVISION
from chart_check.gate.dataset import write_atomically, write_text_atomically
from chart_check.gate.evaluate import roc_auc

GATE_FORMAT = "chart-check-gate-v1"
GATE_FILE = "gate.npz"
GATE_JSON = "gate.json"
DEFAULT_TARGET_FRR = 0.01
DEFAULT_C_GRID = (0.1, 0.3, 1.0, 3.0, 10.0)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to length 1 (a zero row stays zero).

    Args:
        vectors: Array (n, d) or (d,).

    Returns:
        float64 array of the same shape.
    """
    vectors = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


def sigmoid(values: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    values = np.asarray(values, dtype=np.float64)
    # exp of a negative number only: no overflow for large |values|.
    positive = values >= 0
    result = np.empty_like(values)
    result[positive] = 1 / (1 + np.exp(-values[positive]))
    exp = np.exp(values[~positive])
    result[~positive] = exp / (1 + exp)
    return result


def threshold_for_false_reject_rate(chart_scores: Sequence[float] | np.ndarray, target: float) -> float:
    """Return the highest threshold that rejects at most `target` of the charts.

    A picture is accepted when score >= threshold. With n chart scores, at
    most k = floor(target * n) charts may be rejected, so the threshold is
    the (k+1)-th smallest score: the k scores below it are rejected, and
    ties with it are accepted. A higher threshold would reject one more chart.

    Args:
        chart_scores: Scores of the validation charts.
        target: Allowed false-reject rate, in [0, 1).

    Returns:
        The threshold.

    Raises:
        ValueError: Without scores, or with a target outside [0, 1).
    """
    scores = np.sort(np.asarray(chart_scores, dtype=np.float64))
    if scores.size == 0:
        raise ValueError("no chart scores to set the threshold on")
    if not 0 <= target < 1:
        raise ValueError(f"target must be in [0, 1), got {target}")
    # The small epsilon keeps 0.01 * 300 = 3 from becoming 2.9999999.
    allowed = int(math.floor(target * scores.size + 1e-9))
    return float(scores[allowed])


@dataclass
class ChartGate:
    """A logistic-regression head on SigLIP embeddings, with its threshold.

    Attributes:
        coef: Weights (dim,), applied to L2-normalised embeddings.
        intercept: Bias.
        threshold: Accept as a chart when score >= threshold.
        metadata: Embedder, training data, threshold rule, metrics (gate.json).
    """

    coef: np.ndarray
    intercept: float
    threshold: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def scores(self, embeddings: np.ndarray) -> np.ndarray:
        """Return the chart score in [0, 1] of each embedding.

        Args:
            embeddings: Array (n, dim) or (dim,) of SigLIP pooled outputs.

        Returns:
            Array (n,) (or a 0-d array for one vector).
        """
        return sigmoid(l2_normalize(embeddings) @ np.asarray(self.coef, dtype=np.float64) + self.intercept)

    def accepts(self, embeddings: np.ndarray) -> np.ndarray:
        """Return True where the picture is accepted as a chart."""
        return self.scores(embeddings) >= self.threshold

    @property
    def version(self) -> str:
        """A short name for the API's responses (gate.json "version")."""
        return str(self.metadata.get("version", "chart-gate"))

    @classmethod
    def fit(cls, train_x: np.ndarray, train_y: np.ndarray, val_x: np.ndarray, val_y: np.ndarray,
            val_threshold_mask: np.ndarray, target_frr: float = DEFAULT_TARGET_FRR,
            c_grid: Sequence[float] = DEFAULT_C_GRID, seed: int = 0,
            metadata: dict[str, Any] | None = None) -> ChartGate:
        """Fit the head on train, choose C and the threshold on val.

        For each C, a balanced logistic regression is fitted on the training
        embeddings; the threshold is set on the validation pictures selected
        by val_threshold_mask (the real charts) for the target false-reject
        rate, and the false-accept rate of validation non-charts at that
        threshold is measured. The C with the fewest false accepts wins (ties:
        higher validation ROC-AUC, then the smaller C = more regularisation).

        Args:
            train_x: Training embeddings (n, dim).
            train_y: 1 = chart, 0 = not.
            val_x: Validation embeddings.
            val_y: Validation labels.
            val_threshold_mask: Validation charts the threshold is set on.
            target_frr: Allowed false-reject rate on those charts.
            c_grid: Inverse regularisation strengths tried.
            seed: Random state of the solver.
            metadata: Extra metadata stored with the gate.

        Returns:
            The fitted gate; metadata["selection"] lists every C tried.

        Raises:
            ValueError: When a split lacks one of the classes.
        """
        from sklearn.linear_model import LogisticRegression

        train_y, val_y = np.asarray(train_y).astype(int), np.asarray(val_y).astype(int)
        if len(set(train_y.tolist())) < 2 or len(set(val_y.tolist())) < 2:
            raise ValueError("train and val must both hold charts and non-charts")
        train_n = l2_normalize(train_x)
        trials, best = [], None
        for c in c_grid:
            # class_weight="balanced": 10,000 photos must not drown 2,000 charts.
            classifier = LogisticRegression(C=c, class_weight="balanced", max_iter=5_000, random_state=seed)
            classifier.fit(train_n, train_y)
            gate = cls(coef=classifier.coef_[0].astype(np.float32), intercept=float(classifier.intercept_[0]),
                       threshold=0.5)
            val_scores = gate.scores(val_x)
            threshold = threshold_for_false_reject_rate(val_scores[val_threshold_mask], target_frr)
            far = float((val_scores[val_y == 0] >= threshold).mean())
            frr = float((val_scores[val_threshold_mask] < threshold).mean())
            auc = roc_auc(val_y, val_scores)
            trial = {"C": c, "threshold": threshold, "val_false_accept_rate": far,
                     "val_false_reject_rate": frr, "val_roc_auc": auc}
            trials.append(trial)
            key = (far, -auc, c)
            if best is None or key < best[0]:
                best = (key, gate, trial)
        assert best is not None
        _, gate, chosen = best
        gate.threshold = chosen["threshold"]
        gate.metadata = {
            **(metadata or {}),
            "head": {"type": "logistic_regression", "C": chosen["C"], "class_weight": "balanced",
                     "input": "L2-normalised SigLIP pooled embedding"},
            "selection": {"rule": "lowest val false-accept rate at the target false-reject rate, "
                                  "then highest val ROC-AUC, then smallest C", "trials": trials},
        }
        return gate

    def save(self, directory: str | Path) -> Path:
        """Write gate.npz and gate.json atomically.

        Args:
            directory: The folder (created if needed).

        Returns:
            The path of gate.npz.
        """
        directory = Path(directory)
        metadata = {**self.metadata, "format": GATE_FORMAT, "threshold": float(self.threshold),
                    "embedder": {**self.metadata.get("embedder", {}), "model_id": MODEL_ID, "revision": REVISION}}
        text = json.dumps(metadata, indent=2)
        target = directory / GATE_FILE

        def write(partial: Path) -> None:
            # The metadata travels inside the .npz too, so the API needs one file.
            with partial.open("wb") as file:
                np.savez(file, coef=np.asarray(self.coef, dtype=np.float32),
                         intercept=np.array(self.intercept, dtype=np.float64),
                         threshold=np.array(self.threshold, dtype=np.float64), metadata=np.array(text))

        write_atomically(target, write)
        write_text_atomically(directory / GATE_JSON, text)
        return target

    @classmethod
    def load(cls, path: str | Path) -> ChartGate:
        """Load a gate from gate.npz (or a folder holding it).

        Args:
            path: The .npz file or its folder.

        Returns:
            The gate.

        Raises:
            ValueError: When the file is not a chart gate for the pinned SigLIP base.
        """
        path = Path(path)
        if path.is_dir():
            path = path / GATE_FILE
        # allow_pickle=False: a file from a link cannot run code when loaded.
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            gate = cls(coef=data["coef"].astype(np.float32), intercept=float(data["intercept"]),
                       threshold=float(data["threshold"]), metadata=metadata)
        if metadata.get("format") != GATE_FORMAT:
            raise ValueError(f"{path} is not a chart gate ({metadata.get('format')!r})")
        embedder = metadata.get("embedder", {})
        if (embedder.get("model_id"), embedder.get("revision")) != (MODEL_ID, REVISION):
            raise ValueError(f"{path} was trained on another SigLIP base: {embedder}")
        return gate


class ZeroShotGate:
    """Rung 0: chart score from SigLIP text prompts, without training.

    score = the share of the softmax over all prompt logits that goes to the
    chart prompts, where logit = cos(image, prompt) * exp(scale) + bias, as in
    SigLIP's own image-text logits.
    """

    CHART_PROMPTS = ("a chart", "a bar chart", "a line chart", "a pie chart", "a graph of data")
    OTHER_PROMPTS = ("a photo", "a document", "a table", "a page of text")

    def __init__(self, text_embeddings: np.ndarray, logit_scale: float, logit_bias: float,
                 prompts: Sequence[str], n_chart_prompts: int) -> None:
        """Create the baseline from precomputed text embeddings.

        Args:
            text_embeddings: (n_prompts, dim), chart prompts first.
            logit_scale: exp(logit_scale) of the SigLIP model.
            logit_bias: logit_bias of the SigLIP model.
            prompts: The prompts, in the same order.
            n_chart_prompts: How many of the first prompts describe charts.
        """
        self.text_embeddings = np.asarray(text_embeddings, dtype=np.float32)
        self.logit_scale = float(logit_scale)
        self.logit_bias = float(logit_bias)
        self.prompts = list(prompts)
        self.n_chart_prompts = n_chart_prompts
        self.threshold = 0.5

    @classmethod
    def from_pretrained(cls, chart_prompts: Sequence[str] = CHART_PROMPTS,
                        other_prompts: Sequence[str] = OTHER_PROMPTS) -> ZeroShotGate:
        """Embed the prompts with the text tower of the pinned SigLIP base.

        Returns:
            The baseline (threshold 0.5 until set on validation).
        """
        import torch
        from transformers import AutoTokenizer, SiglipModel

        prompts = [*chart_prompts, *other_prompts]
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
        model = SiglipModel.from_pretrained(MODEL_ID, revision=REVISION, attn_implementation="eager").float().eval()
        # SigLIP was trained with texts padded to 64 tokens: padding="max_length".
        tokens = tokenizer(prompts, padding="max_length", return_tensors="pt")
        with torch.inference_mode():
            text = model.text_model(input_ids=tokens["input_ids"]).pooler_output
            scale, bias = float(model.logit_scale.exp()), float(model.logit_bias)
        return cls(text.float().numpy(), scale, bias, prompts, len(chart_prompts))

    def scores(self, embeddings: np.ndarray) -> np.ndarray:
        """Return the zero-shot chart score of each image embedding.

        Args:
            embeddings: Image embeddings (n, dim).

        Returns:
            Array (n,) in [0, 1].
        """
        logits = l2_normalize(embeddings) @ l2_normalize(self.text_embeddings).T
        logits = logits * self.logit_scale + self.logit_bias
        # Softmax over prompts (shifted by the row maximum for stability).
        logits -= logits.max(axis=-1, keepdims=True)
        weights = np.exp(logits)
        weights /= weights.sum(axis=-1, keepdims=True)
        return weights[..., :self.n_chart_prompts].sum(axis=-1)

    def save(self, path: str | Path) -> None:
        """Write the baseline (text embeddings, scale, bias, prompts, threshold) to one .npz."""
        def write(partial: Path) -> None:
            with partial.open("wb") as file:
                np.savez(file, text_embeddings=self.text_embeddings, logit_scale=self.logit_scale,
                         logit_bias=self.logit_bias, prompts=np.array(self.prompts),
                         n_chart_prompts=self.n_chart_prompts, threshold=self.threshold)

        write_atomically(Path(path), write)

    @classmethod
    def load(cls, path: str | Path) -> ZeroShotGate:
        """Read a baseline written by save()."""
        with np.load(path, allow_pickle=False) as data:
            gate = cls(data["text_embeddings"], float(data["logit_scale"]), float(data["logit_bias"]),
                       [str(prompt) for prompt in data["prompts"]], int(data["n_chart_prompts"]))
            gate.threshold = float(data["threshold"])
        return gate

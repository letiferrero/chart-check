"""SigLIP vision transformer (base or so400m) with the two heads.

The picture becomes 576 (base) or 729 (so400m) patch tokens, which pass
through the transformer blocks. Only the **last N blocks** are trained
(2 of 12 for base, 6 of 27 for so400m); the first ones stay frozen. Then
the final layer norm and SigLIP's attention-pooling head give one vector
per chart, read by the two heads.

Because the first blocks never change, their output (the *prefix tokens*)
can be computed once and stored: ``PrefixCache`` keeps it on disk in
float16 and training reads it back as float32. That is the team's trick to
train on a small GPU (Tesla P4). The same float16 rounding is applied when
the prefix is computed on the fly, and by the API, so all three paths give
the same numbers.

Module names follow the team's ``Tail`` (``blocks``, ``norm``,
``pooler``): ``export_api_tail`` writes the tensors of the
``chart-check-siglip-tail-v1`` file, loadable by the API's ``make_tail``
with ``strict=True``, as a ``chart-check-siglip-tail-v2`` file. v2 adds
what the training did: ``preprocessing`` (charts padded to white squares
before the SigLIP processor; the v1 server stretches them) and the real
``selection`` rule. A v1 server refuses v2 files, so it never serves a
model with other pictures or under another checkpoint rule than it was
trained with.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from chart_check.preprocessing import ISSUE_LABELS, SQUARE_PADDING
from chart_check.training.data.transforms import SiglipPreprocess
from chart_check.training.models.base import ChartClassifier
from chart_check.training.runtime import autocast

logger = logging.getLogger(__name__)

API_FORMAT = "chart-check-siglip-tail-v2"
# The tail the API rebuilds: the last 2 blocks of SigLIP base (768 features).
API_TAIL_BLOCKS = 2
API_HIDDEN_SIZE = 768


def run_block(block: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    """Run one SigLIP encoder layer (some versions return a tuple)."""
    output = block(hidden, attention_mask=None)
    return output[0] if isinstance(output, tuple) else output


class SiglipClassifier(ChartClassifier):
    """SigLIP image tower: frozen prefix, trainable tail, two heads.

    Args:
        hf_id: Hugging Face model id, e.g. ``google/siglip-base-patch16-384``.
        revision: Pinned commit of that model.
        trainable_blocks: How many of the last transformer blocks train.
        dropout: Dropout before the heads.
        pretrained: Load the pretrained weights (else random, for tests).
        vision_model: An already built ``SiglipVisionModel`` (tests).
        processor: An already built image processor (tests); by default the
            official processor of ``hf_id`` / ``revision`` is loaded.
        image_size: Input side when no processor is available.
    """

    family = "siglip"

    def __init__(
        self,
        hf_id: str,
        revision: str | None,
        trainable_blocks: int,
        dropout: float = 0.1,
        pretrained: bool = True,
        vision_model: Any = None,
        processor: Any = None,
        image_size: int = 384,
    ) -> None:
        if vision_model is None:
            vision_model = self._load_vision_model(hf_id, revision, pretrained)
        super().__init__(feature_dim=vision_model.config.hidden_size, dropout=dropout)
        self.hf_id = hf_id
        self.revision = revision
        self.image_size = image_size
        self._processor = processor
        layers = list(vision_model.encoder.layers)
        if not 1 <= trainable_blocks <= len(layers):
            raise ValueError(f"trainable_blocks must be in 1..{len(layers)}, got {trainable_blocks}")
        # Step 1: split the encoder into the frozen prefix and the trained tail.
        self.embeddings = vision_model.embeddings
        self.prefix_blocks = nn.ModuleList(layers[: len(layers) - trainable_blocks])
        self.blocks = nn.ModuleList(layers[len(layers) - trainable_blocks:])
        self.norm = vision_model.post_layernorm
        self.pooler = vision_model.head
        # Step 2: freeze the prefix for good (it is never in an optimizer).
        self.embeddings.requires_grad_(False)
        self.prefix_blocks.requires_grad_(False)

    @staticmethod
    def _load_vision_model(hf_id: str, revision: str | None, pretrained: bool) -> Any:
        """Download (or read from the Hugging Face cache) the image tower."""
        from transformers import SiglipVisionConfig, SiglipVisionModel

        if pretrained:
            # "eager" attention, as the team's training and API code.
            return SiglipVisionModel.from_pretrained(hf_id, revision=revision, attn_implementation="eager")
        config = SiglipVisionConfig.from_pretrained(hf_id, revision=revision)
        return SiglipVisionModel(config)

    @property
    def num_prefix_blocks(self) -> int:
        """Frozen transformer blocks."""
        return len(self.prefix_blocks)

    def preprocessor(self) -> SiglipPreprocess:
        """The official SigLIP image processor of the pinned revision."""
        if self._processor is None and self.revision is not None:
            from transformers import AutoImageProcessor

            # The same call as the API, so training and serving agree.
            self._processor = AutoImageProcessor.from_pretrained(self.hf_id, revision=self.revision)
        return SiglipPreprocess(self._processor, size=self.image_size)

    def prefix_tokens(self, pixels: torch.Tensor) -> torch.Tensor:
        """Pictures -> tokens after the frozen blocks (no gradients)."""
        with torch.no_grad():
            hidden = self.embeddings(pixels)
            for block in self.prefix_blocks:
                hidden = run_block(block, hidden)
        return hidden

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        """Pictures ``(B, 3, H, W)`` or cached tokens ``(B, T, D)`` -> features.

        Both paths round the prefix tokens to float16 first, like the cache
        and the API, then compute in the tail's own dtype.
        """
        hidden = self.prefix_tokens(inputs) if inputs.ndim == 4 else inputs
        hidden = hidden.to(torch.float16).to(self.norm.weight.dtype)
        for block in self.blocks:
            hidden = run_block(block, hidden)
        return self.pooler(self.norm(hidden))

    def trainable_modules(self) -> list[nn.Module]:
        """Only the tail can train; the prefix stays frozen."""
        return [self.blocks, self.norm, self.pooler]

    def checkpoint_state(self) -> dict[str, torch.Tensor]:
        """Tail + heads only: the prefix is identified by the pinned revision."""
        return {
            key: value.detach().cpu().clone()
            for key, value in self.state_dict().items()
            if not key.startswith(("embeddings.", "prefix_blocks."))
        }

    def load_checkpoint_state(self, state: dict[str, torch.Tensor]) -> None:
        """Load a tail checkpoint; only the frozen prefix may be absent."""
        result = self.load_state_dict(state, strict=False)
        missing = [k for k in result.missing_keys if not k.startswith(("embeddings.", "prefix_blocks."))]
        if missing or result.unexpected_keys:
            raise RuntimeError(f"Checkpoint mismatch: missing {missing[:5]}, unexpected {result.unexpected_keys[:5]}")

    def export_api_tail(self, selection: str, stage: str = "real_adaptation") -> dict[str, Any]:
        """The weights as a ``chart-check-siglip-tail-v2`` file.

        See ``api_tail_payload``.

        Args:
            selection: The checkpoint rule used (``ExperimentConfig.selection_rule``).
            stage: ``real_adaptation`` when the last stage trained on real
                charts (the only stage the API accepts).
        """
        return api_tail_payload(self.checkpoint_state(), self.hf_id, self.revision, stage=stage, selection=selection)


def api_tail_payload(state: dict[str, torch.Tensor], hf_id: str, revision: str | None, *,
                     selection: str, stage: str = "real_adaptation") -> dict[str, Any]:
    """Turn a SigLIP checkpoint into a ``chart-check-siglip-tail-v2`` file.

    The tensors are those of the API's ``chart-check-siglip-tail-v1``: it
    rebuilds ``Tail(blocks, norm, pooler, heads)`` from the pinned base
    model and loads ``model_state_dict`` with ``strict=True``. Our two
    heads become the team's single ``heads.1`` linear layer (13 rows: binary
    first, then the 12 issues). The metadata adds how the model was
    trained, which a server must reproduce: ``preprocessing`` (pad to a
    white square before the processor) and ``selection``.

    Args:
        state: ``SiglipClassifier.checkpoint_state()`` (tail + heads).
        hf_id: Base model id.
        revision: Base model revision.
        selection: ``binary_macro_f1`` (best validation epoch) or
            ``last_epoch``: the rule that picked these weights. Required, so
            an export never names another rule than the run used.
        stage: ``real_adaptation`` for a model whose last stage trained on
            real charts.
    """
    tail = {k: v.detach().cpu().clone() for k, v in state.items() if k.startswith(("blocks.", "norm.", "pooler."))}
    # Stack binary (1 row) + issues (12 rows) into one 13-row layer.
    tail["heads.1.weight"] = torch.cat([state["head_binary.weight"], state["head_issues.weight"]]).detach().cpu().clone()
    tail["heads.1.bias"] = torch.cat([state["head_binary.bias"], state["head_issues.bias"]]).detach().cpu().clone()
    blocks = len({k.split(".")[1] for k in tail if k.startswith("blocks.")})
    hidden = int(tail["heads.1.weight"].shape[1])
    if blocks != API_TAIL_BLOCKS or hidden != API_HIDDEN_SIZE:
        logger.warning(
            "This tail has %d blocks and %d features; the current API serves 2 blocks of SigLIP base "
            "(768). It needs MODEL_ID, REVISION and make_tail generalised first.", blocks, hidden,
        )
    return {
        "format": API_FORMAT,
        "model_id": hf_id,
        "revision": revision,
        "category_order": list(ISSUE_LABELS),
        "stage": stage,
        "selection": selection,
        "preprocessing": SQUARE_PADDING,
        "threshold": 0.5,
        "prefix_storage_dtype": "float16",
        "tail_blocks": blocks,
        "hidden_size": hidden,
        "model_state_dict": tail,
    }


class PrefixCache:
    """Frozen-prefix tokens of a chart dataset, stored once as float16 on disk.

    One folder per (charts, model, revision, prefix depth, preprocessing):
    seeds and recipes that see the same charts share it.

    Args:
        root: Folder for all caches (e.g. ``runs/_cache/prefix``).
        model: The SigLIP classifier whose prefix is cached.
    """

    def __init__(self, root: str | Path, model: SiglipClassifier) -> None:
        self.root = Path(root)
        self.model = model

    def fingerprint(self, dataset: Any) -> str:
        """Identify a cache by what it contains."""
        description = {
            "version": 1,
            "keys": [str(k) for k in dataset.metadata()["key"]],
            "model": self.model.hf_id,
            "revision": self.model.revision,
            "prefix_blocks": self.model.num_prefix_blocks,
            "preprocessing": self.model.preprocessor().describe(),
        }
        return hashlib.sha256(json.dumps(description, sort_keys=True).encode("utf-8")).hexdigest()[:20]

    def tokens_for(self, dataset: Any, device: str, batch_size: int = 16, precision: str = "fp32",
                   num_workers: int = 0) -> np.ndarray:
        """Return the cached tokens of ``dataset`` (building them if needed).

        Args:
            dataset: A ``ChartDataset`` without augmentation.
            device: Where the prefix runs.
            batch_size: Charts per forward pass.
            precision: ``fp32`` / ``bf16`` / ``fp16`` autocast while building.
            num_workers: DataLoader workers that decode pictures.

        Returns:
            A read-only memory map of shape ``(charts, tokens, features)``.
        """
        if not dataset.cacheable:
            raise ValueError("Augmented charts change every epoch: they cannot be cached")
        folder = self.root / self.fingerprint(dataset)
        tokens_path, meta_path = folder / "tokens.npy", folder / "meta.json"
        folder.mkdir(parents=True, exist_ok=True)
        # Two runs (e.g. two grids at once) may need the same cache: the first
        # builds it, the others wait on the lock and then reuse it.
        with open(folder / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (meta_path.exists() and json.loads(meta_path.read_text()).get("status") == "complete"):
                logger.info("Building the prefix cache for %d charts in %s", len(dataset), folder)
                self._build(dataset, tokens_path, device, batch_size, precision, num_workers)
                meta_path.write_text(json.dumps({"status": "complete", "charts": len(dataset),
                                                 "model": self.model.hf_id, "revision": self.model.revision,
                                                 "prefix_blocks": self.model.num_prefix_blocks}, indent=2))
        return np.load(tokens_path, mmap_mode="r")

    def _build(self, dataset: Any, path: Path, device: str, batch_size: int, precision: str, num_workers: int) -> None:
        """Run the frozen prefix over every chart and write the tokens."""
        from torch.utils.data import DataLoader

        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        partial = path.with_name(path.name + ".part")
        tokens = None
        self.model.eval()
        start = 0
        for pixels, _ in loader:
            with autocast(device, precision):
                hidden = self.model.prefix_tokens(pixels.to(device))
            batch = hidden.to(torch.float16).cpu().numpy()
            if tokens is None:
                # The shape is known after the first batch.
                tokens = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16,
                                                   shape=(len(dataset), *batch.shape[1:]))
            tokens[start:start + len(batch)] = batch
            start += len(batch)
        if tokens is None:
            raise ValueError("Empty dataset: nothing to cache")
        tokens.flush()
        del tokens
        # Only a complete file gets the final name.
        partial.replace(path)


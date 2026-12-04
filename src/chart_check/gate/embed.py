"""The frozen SigLIP embedder of the chart gate, and its on-disk cache.

The gate embeds a picture with the *original* vision tower of the same
pinned SigLIP base the deployed classifier uses (google/siglip-base-patch16-384
at REVISION): patch embeddings -> 12 encoder blocks -> post-layernorm ->
attention-pooling head = one 768-d vector per picture.

The deployed SigLIP classifier keeps blocks 0-9 frozen and fine-tunes blocks
10-11 (see chart_check.api.siglip.make_tail). The output of the frozen
prefix (embeddings + blocks 0-9) is therefore the same for the classifier and
the gate: at serving time the gate reuses the classifier's prefix and only
runs its own copies of the *original* blocks 10-11 and pooling head
(embed_from_prefix), about a sixth of a full pass.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from chart_check.api.siglip import MODEL_ID, REVISION
from chart_check.gate.dataset import GateDataset, ManifestRow, write_atomically, write_text_atomically
from chart_check.gate.sources import to_rgb

logger = logging.getLogger(__name__)

# Blocks after the shared prefix. Must equal the number of blocks the
# classifier fine-tunes (make_tail takes base.encoder.layers[-2:]).
TAIL_BLOCKS = 2
EMBEDDING_DIM = 768


def run_block(block: Any, hidden: Any) -> Any:
    """Run one SigLIP encoder block, exactly as the serving code does.

    Args:
        block: A SiglipEncoderLayer.
        hidden: Tokens (batch, 576, 768).

    Returns:
        The block's output tokens.
    """
    output = block(hidden, attention_mask=None)
    # Older transformers versions return a tuple, newer ones the tensor.
    return output[0] if isinstance(output, tuple) else output


class FrozenSiglipEmbedder:
    """The pinned SigLIP vision tower, frozen, giving one pooled vector per picture."""

    def __init__(self, model: Any = None, processor: Any = None, device: str = "cpu",
                 batch_size: int = 16) -> None:
        """Load the pinned base (or use the given model and processor, for tests).

        Args:
            model: A SiglipVisionModel; None loads MODEL_ID at REVISION.
            processor: Its image processor; None loads the official one.
            device: "cpu", "cuda" or "auto".
            batch_size: Pictures per forward pass.
        """
        import torch

        if model is None or processor is None:
            from transformers import AutoImageProcessor, SiglipVisionModel

            # The same calls as SiglipChartModel: same weights, same processor.
            processor = AutoImageProcessor.from_pretrained(MODEL_ID, revision=REVISION)
            model = SiglipVisionModel.from_pretrained(MODEL_ID, revision=REVISION, attn_implementation="eager")
        self.device = self.resolve_device(device)
        # float32 everywhere: the gate must score the same on a GPU and on Cloud Run's CPU.
        self.model = model.float().eval().to(self.device)
        self.model.requires_grad_(False)
        self.processor = processor
        self.batch_size = batch_size
        self._torch = torch

    @staticmethod
    def resolve_device(device: str) -> str:
        """Turn "auto" into "cuda" when a GPU is visible, else "cpu"."""
        if device != "auto":
            return device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def describe(self) -> dict[str, Any]:
        """Return what gate.json records about the embedder."""
        return {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "output": "pooler_output (original blocks 0-11, post_layernorm, attention-pooling head)",
            "dim": int(self.model.config.hidden_size),
            "dtype": "float32",
            "tail_blocks": TAIL_BLOCKS,
            "preprocessing": "alpha composited onto white, RGB, official SigLIP processor (384 x 384)",
        }

    def pixel_values(self, images: Sequence[Image.Image]) -> Any:
        """Preprocess pictures as serving does: white background, official processor.

        Args:
            images: PIL images.

        Returns:
            A float tensor (n, 3, 384, 384) on the embedder's device.
        """
        batch = self.processor(images=[to_rgb(image) for image in images], return_tensors="pt")
        return batch["pixel_values"].to(self.device)

    def prefix(self, pixel_values: Any) -> Any:
        """Run the shared frozen prefix: patch embeddings and blocks 0-9.

        Args:
            pixel_values: Output of pixel_values().

        Returns:
            Tokens (n, 576, 768).
        """
        hidden = self.model.embeddings(pixel_values)
        for block in self.model.encoder.layers[:-TAIL_BLOCKS]:
            hidden = run_block(block, hidden)
        return hidden

    def pooled_from_prefix(self, hidden: Any) -> Any:
        """Run the original blocks 10-11, the post-layernorm and the pooling head.

        Args:
            hidden: Tokens from prefix() (or from the classifier's prefix).

        Returns:
            A tensor (n, 768).
        """
        for block in self.model.encoder.layers[-TAIL_BLOCKS:]:
            hidden = run_block(block, hidden)
        return self.model.head(self.model.post_layernorm(hidden))

    def embed(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Embed pictures with the full original tower.

        Args:
            images: PIL images.

        Returns:
            A float32 array (n, 768).
        """
        torch = self._torch
        vectors = []
        with torch.inference_mode():
            for start in range(0, len(images), self.batch_size):
                pixels = self.pixel_values(images[start:start + self.batch_size])
                vectors.append(self.pooled_from_prefix(self.prefix(pixels)).float().cpu().numpy())
        if not vectors:
            return np.zeros((0, int(self.model.config.hidden_size)), dtype=np.float32)
        return np.concatenate(vectors).astype(np.float32)

    def embed_from_prefix(self, hidden: Any) -> np.ndarray:
        """Embed from the output of a prefix that was already computed.

        Args:
            hidden: Tokens (n, 576, 768) after embeddings + blocks 0-9, in float32.

        Returns:
            A float32 array (n, 768), equal to embed() on the same pictures.
        """
        torch = self._torch
        with torch.inference_mode():
            pooled = self.pooled_from_prefix(hidden.to(self.device).float())
        return pooled.float().cpu().numpy().astype(np.float32)


class EmbeddingCache:
    """Embeddings of a gate dataset, stored per source in resumable parts.

    Layout: <root>/meta.json (the embedder) and <root>/<source>/part-00000.npz
    (arrays "ids" and "vectors"), one part per chunk of the manifest. A part
    that exists with the right ids is never computed again, so an interrupted
    run continues where it stopped.
    """

    def __init__(self, root: str | Path) -> None:
        """Point at the cache folder.

        Args:
            root: E.g. data/gate/embeddings.
        """
        self.root = Path(root)

    def check_meta(self, meta: dict[str, Any]) -> None:
        """Record the embedder, or refuse to mix embeddings of another one.

        Raises:
            ValueError: When the cache was made with another model or revision.
        """
        path = self.root / "meta.json"
        if path.exists():
            stored = json.loads(path.read_text(encoding="utf-8"))
            for key in ("model_id", "revision", "output", "dtype"):
                if stored.get(key) != meta.get(key):
                    raise ValueError(f"{self.root} holds embeddings with another {key}: "
                                     f"{stored.get(key)!r} != {meta.get(key)!r}. Use another --out.")
            return
        write_text_atomically(path, json.dumps(meta, indent=2))

    def part_path(self, source: str, index: int) -> Path:
        """Return the file of one chunk of a source."""
        return self.root / source / f"part-{index:05d}.npz"

    @staticmethod
    def _read_part(path: Path) -> tuple[list[str], np.ndarray]:
        """Read a part file (ids, vectors); no pickled objects are allowed."""
        with np.load(path, allow_pickle=False) as data:
            return [str(item) for item in data["ids"]], data["vectors"]

    def embed_source(self, embedder: FrozenSiglipEmbedder, dataset: GateDataset, rows: list[ManifestRow],
                     chunk_size: int = 256) -> int:
        """Embed the pictures of one source that are not cached yet.

        Args:
            embedder: The embedder.
            dataset: The dataset the rows belong to (to open the pictures).
            rows: The manifest rows of one source, in manifest order.
            chunk_size: Pictures per part file.

        Returns:
            How many pictures were embedded now (0 when all were cached).
        """
        if not rows:
            return 0
        source = rows[0].source
        computed = 0
        n_parts = -(-len(rows) // chunk_size)
        for index in range(n_parts):
            chunk = rows[index * chunk_size:(index + 1) * chunk_size]
            ids = [row.id for row in chunk]
            path = self.part_path(source, index)
            if path.exists() and self._read_part(path)[0] == ids:
                continue
            vectors = embedder.embed([dataset.open_image(row) for row in chunk])

            def write(partial: Path, ids: list[str] = ids, vectors: np.ndarray = vectors) -> None:
                # A file object, so numpy does not add ".npz" to the ".part" name.
                with partial.open("wb") as file:
                    np.savez(file, ids=np.array(ids), vectors=vectors)

            write_atomically(path, write)
            computed += len(chunk)
            logger.info("%s: embedded %d / %d", source, min((index + 1) * chunk_size, len(rows)), len(rows))
        # A smaller manifest than last time: drop the parts beyond its end.
        for stale in sorted((self.root / source).glob("part-*.npz"))[n_parts:]:
            stale.unlink()
        return computed

    def load(self, rows: list[ManifestRow]) -> np.ndarray:
        """Return the cached vectors of manifest rows, in the same order.

        Args:
            rows: Rows of one or several sources.

        Returns:
            A float32 array (len(rows), dim).

        Raises:
            KeyError: When a row has no cached embedding (run the embed step).
        """
        by_id: dict[tuple[str, str], np.ndarray] = {}
        for source in sorted({row.source for row in rows}):
            for path in sorted((self.root / source).glob("part-*.npz")):
                ids, vectors = self._read_part(path)
                by_id.update({(source, identifier): vector for identifier, vector in zip(ids, vectors)})
        missing = [row.id for row in rows if (row.source, row.id) not in by_id]
        if missing:
            raise KeyError(f"{len(missing)} pictures have no embedding (e.g. {missing[:3]}): run the embed step")
        return np.stack([by_id[(row.source, row.id)] for row in rows]).astype(np.float32)

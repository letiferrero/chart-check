"""PyTorch datasets over the Arrow charts, and the DataLoader builder."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from chart_check.training.data.sources import metadata_frame
from chart_check.training.data.transforms import ChartTransform
from chart_check.training.labels import TargetEncoder

# Columns copied into prediction files when the dataset has them.
ID_COLUMNS = ("key", "misviz_index", "official", "site", "group", "t1", "t2")


class ChartDataset(Dataset):
    """Charts of one Arrow dataset as ``(input, target)`` pairs.

    Args:
        arrow: A Hugging Face ``Dataset`` with ``image`` and label columns.
        encoder: Builds the 13 targets from the label column.
        transform: Picture -> model input.
        is_synthetic: Whether these are synthetic charts.
        train: Training mode (synthetic charts are augmented).
        tokens: Optional cached SigLIP prefix tokens, one row per chart
            (``PrefixCache``). When given, items are tokens, not pictures.
    """

    def __init__(
        self,
        arrow: Any,
        encoder: TargetEncoder,
        transform: ChartTransform,
        is_synthetic: bool = False,
        train: bool = False,
        tokens: np.ndarray | None = None,
    ) -> None:
        self.arrow = arrow
        self.transform = transform
        self.is_synthetic = is_synthetic
        self.train = train
        self.tokens = tokens
        # Only the picture column is decoded per item: faster than whole rows.
        self.images = arrow.select_columns(["image"])
        # Targets are computed once, from the label column only.
        column = encoder.column(is_synthetic)
        if column not in arrow.column_names:
            raise KeyError(f"Label column {column!r} not in the dataset ({arrow.column_names})")
        labels = metadata_frame(arrow, [column])[column]
        self.targets = encoder.encode_many([list(issues) for issues in labels])
        if tokens is not None and len(tokens) != len(arrow):
            raise ValueError(f"{len(tokens)} cached token rows for {len(arrow)} charts")

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """One chart: model input and its 13 targets."""
        if self.tokens is not None:
            # Cached float16 tokens: the model casts them to its own dtype.
            inputs = torch.from_numpy(np.array(self.tokens[index]))
        else:
            picture = self.images[index]["image"]
            inputs = self.transform(picture, is_synthetic=self.is_synthetic, train=self.train)
        return inputs, torch.from_numpy(self.targets[index])

    def with_tokens(self, tokens: np.ndarray) -> ChartDataset:
        """The same charts, read from cached prefix tokens instead of pictures."""
        if len(tokens) != len(self):
            raise ValueError(f"{len(tokens)} cached token rows for {len(self)} charts")
        clone = copy.copy(self)
        clone.tokens = tokens
        return clone

    def picture(self, index: int) -> Any:
        """The raw PIL picture of one chart."""
        return self.images[index]["image"]

    @property
    def cacheable(self) -> bool:
        """True when the inputs never change (no random augmentation)."""
        return not self.transform.augments(self.is_synthetic, self.train)

    def metadata(self) -> pd.DataFrame:
        """The identifying columns of every chart (for prediction files)."""
        columns = [c for c in ID_COLUMNS if c in self.arrow.column_names]
        frame = metadata_frame(self.arrow, columns)
        frame["is_synthetic"] = self.is_synthetic
        return frame


def build_loader(
    datasets: list[ChartDataset],
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> tuple[DataLoader, torch.Generator]:
    """A DataLoader over one or several chart datasets.

    Args:
        datasets: The parts (several for the ``mix`` recipe).
        batch_size: Charts per batch.
        shuffle: Shuffle every epoch (training).
        seed: Seed of the shuffling generator.
        num_workers: Worker processes that decode pictures.
        pin_memory: Faster copies to the GPU.

    Returns:
        The loader and its random generator (saved in checkpoints so a
        resumed run sees the same order).
    """
    dataset: Dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return loader, generator

"""Load local datasets while preserving their original partitions."""

from pathlib import Path

import pandas as pd
from datasets import load_from_disk


def load_data(data_root):
    """Return synthetic metadata and real data with working validation."""
    data_root = Path(data_root)

    # Load local data without triggering downloads.
    synthetic = pd.read_json(
        data_root / "synthetic" / "misviz_synth.json"
    )
    real = load_from_disk(str(data_root / "real" / "hf_dataset"))

    # Guard the positional exclusion against unexpected dataset sizes.
    expected = {"train": 131, "validation": 396, "test": 2077}
    actual = {split: len(data) for split, data in real.items()}
    if actual != expected:
        raise ValueError(f"Unexpected real dataset sizes: {actual}")

    # Retain original row positions for image–target alignment.
    for split in real:
        real[split] = real[split].add_column(
            "original_index", list(range(len(real[split])))
        )

    # Exclude the audited validation duplicate; preserve the test set.
    real["validation"] = real["validation"].select(
        [i for i in range(396) if i != 34]
    )

    return synthetic, real

"""Download real Misviz data from Hugging Face or reuse local data."""

from pathlib import Path
from datasets import load_dataset, load_from_disk

# Use the same locations as the exploration notebook.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "raw_data"
OUTPUT = DATA_ROOT / "real" / "hf_dataset"


def main():
    # Reuse the saved dataset without downloading it again.
    if OUTPUT.exists():
        print("Loading existing real dataset.")
        dataset = load_from_disk(str(OUTPUT))

    else:
        # Requires approved access and a previously saved HF login.
        print("Downloading real dataset from Hugging Face.")
        dataset = load_dataset(
            "UKPLab/misviz",
            token=True,
            cache_dir=str(DATA_ROOT / "archives" / "huggingface-cache"),
        )

        # Save locally for future notebook runs.
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        dataset.save_to_disk(str(OUTPUT))

    # Check record counts; image integrity is audited separately.
    expected_counts = {
        "train": 131,       # Original real development split.
        "validation": 396,
        "test": 2077,
    }

    for split, expected in expected_counts.items():
        actual = len(dataset[split])

        if actual != expected:
            raise ValueError(
                f"{split}: expected {expected} records, found {actual}."
            )

        print(f"{split}: {actual:,} records")

    print("Real dataset ready.")


# Run setup only when this file is explicitly executed.
if __name__ == "__main__":
    main()

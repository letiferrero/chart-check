import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chart_check.cache import build_split_cache, get_split_cache_dir
from chart_check.data import load_data
from chart_check.preprocessing import ISSUE_LABELS, prepare_image


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for building preprocessed split caches."""
    parser = argparse.ArgumentParser(
        description="Preprocess dataset records into uint8 numpy cache files."
    )
    parser.add_argument(
        "--domain",
        type=str,
        required=True,
        choices=["synthetic", "real"],
        help="Source domain name ('synthetic' or 'real').",
    )
    parser.add_argument(
        "--split",
        type=str,
        required=True,
        help="Dataset split name (e.g., train, train_small, validation, val, or test).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root directory containing 'synthetic/misviz_synth.json' and 'real/hf_dataset'.",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        required=True,
        help="Base output directory where cached split folders are stored.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        nargs=2,
        default=[224, 224],
        metavar=("HEIGHT", "WIDTH"),
        help="Target image dimensions as HEIGHT WIDTH (default: 224 224).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on the number of records to preprocess.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=1000,
        help="Print progress every N samples (0 to disable).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate cache files even if they already exist.",
    )
    return parser.parse_args()


def _synthetic_records(synthetic_df: pd.DataFrame, split: str) -> list[dict[str, Any]]:
    """Extract row dictionaries from the synthetic metadata DataFrame for a split."""
    df = synthetic_df
    if "split" in df.columns:
        if split in set(df["split"].dropna().unique()):
            df = df[df["split"] == split]
        elif split == "train_small" and "train" in set(df["split"].dropna().unique()):
            df = df[df["split"] == "train"]

    records = [row.to_dict() for _, row in df.iterrows()]
    for rec in records:
        rec["source_domain"] = "synthetic"
    return records


def _real_records(real_ds: Any, split: str) -> list[dict[str, Any]]:
    """Extract row dictionaries from the Hugging Face real DatasetDict for a split."""
    resolved_split = "validation" if split == "val" else split
    if resolved_split not in real_ds:
        available = list(real_ds.keys())
        raise KeyError(
            f"Split {split!r} (resolved as {resolved_split!r}) not found in real dataset. "
            f"Available splits: {available}"
        )

    split_data = real_ds[resolved_split]
    records: list[dict[str, Any]] = []
    for row in split_data:
        rec = dict(row)
        rec["source_domain"] = "real"
        records.append(rec)
    return records


def load_records(data_root: Path, domain: str, split: str) -> list[dict[str, Any]]:
    """Load dataset records for the requested domain and split via ``load_data``."""
    synthetic_df, real_ds = load_data(data_root)
    if domain == "synthetic":
        return _synthetic_records(synthetic_df, split=split)
    if domain == "real":
        return _real_records(real_ds, split=split)
    raise ValueError(f"Unsupported domain: {domain!r}")


def _resolve_image_source(record: dict[str, Any], data_root: Path, domain: str) -> Any:
    """Resolve a PIL Image or image path from a synthetic or real record."""
    for key in ("image", "img"):
        if key in record and record[key] is not None:
            val = record[key]
            if isinstance(val, Image.Image):
                return val
            if isinstance(val, (str, Path)):
                candidate = Path(val)
                return candidate if candidate.is_absolute() else data_root / domain / candidate

    for path_key in ("image_path", "filepath", "file_path", "path"):
        if path_key in record and record[path_key]:
            candidate = Path(record[path_key])
            return candidate if candidate.is_absolute() else data_root / domain / candidate

    raise KeyError(
        f"Could not find an image or image path in record keys: {list(record.keys())}"
    )


def _prepare_record_image(
    record: dict[str, Any],
    size: tuple[int, int],
    data_root: Path,
    domain: str,
) -> Any:
    """Load a record image and apply resize-with-padding in the 0-255 range."""
    source = _resolve_image_source(record, data_root=data_root, domain=domain)
    if isinstance(source, Image.Image):
        img = source
    else:
        with Image.open(source) as opened:
            img = opened.copy()
    return prepare_image(img, size=size)


def _extract_record_targets(record: dict[str, Any]) -> tuple[list[float], float, str]:
    """Extract multi-label targets, binary flag, and source domain from a record."""
    if "y_categories" in record and record["y_categories"] is not None:
        categories = [float(v) for v in record["y_categories"]]
    else:
        active_labels = set(record.get("labels", record.get("issues", [])))
        categories = [1.0 if label in active_labels else 0.0 for label in ISSUE_LABELS]

    if "y_binary" in record and record["y_binary"] is not None:
        binary_target = float(record["y_binary"])
    else:
        binary_target = 1.0 if any(v > 0.0 for v in categories) else 0.0

    domain = str(record.get("source_domain", ""))
    return categories, binary_target, domain


def main() -> None:
    """Entry point for generating a preprocessed split cache."""
    args = parse_args()
    img_size = (int(args.img_size[0]), int(args.img_size[1]))

    records = load_records(
        data_root=args.data_root,
        domain=args.domain,
        split=args.split,
    )
    if args.max_samples is not None:
        records = records[: args.max_samples]

    cache_dir = get_split_cache_dir(
        cache_root=args.cache_root,
        source_domain=args.domain,
        split=args.split,
        img_size=img_size,
    )

    build_split_cache(
        records=records,
        prepare_image_fn=lambda rec, sz: _prepare_record_image(
            rec, size=sz, data_root=args.data_root, domain=args.domain
        ),
        extract_targets_fn=_extract_record_targets,
        cache_dir=cache_dir,
        img_size=img_size,
        log_every=args.log_every,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()

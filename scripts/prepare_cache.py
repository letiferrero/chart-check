from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chart_check.cache import (  # noqa: E402
    _select_real_records,
    _synthetic_records,
    build_split_cache,
    get_split_cache_dir,
)
from chart_check.data import load_data  # noqa: E402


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
        help="Exact dataset split name (e.g., train, val, validation, or test).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root directory containing synthetic and real dataset sources.",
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
        help="Optional cap on the number of records before image loading/encoding.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=128,
        help="Number of samples per incremental memmap chunk (default: 128).",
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
        help="Regenerate cache files even when a valid complete cache already exists.",
    )
    return parser.parse_args()


def _real_records(real_ds: Any, split: str) -> list[dict[str, Any]]:
    """Extract row dictionaries from the real dataset container for an exact split."""
    if split not in real_ds:
        available = list(real_ds.keys()) if hasattr(real_ds, "keys") else []
        raise KeyError(
            f"Split {split!r} not found in real dataset. Available splits: {available}"
        )

    split_data = real_ds[split]
    records: list[dict[str, Any]] = []
    for row in split_data:
        rec = dict(row)
        rec["source_domain"] = "real"
        records.append(rec)
    return records


def load_records(
    data_root: Path,
    domain: str,
    split: str,
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Load exact split records for the requested domain and apply max_samples early."""
    synthetic_df, real_ds = load_data(data_root)
    if domain == "synthetic":
        records = _synthetic_records(synthetic_df, split=split)
        for rec in records:
            rec["source_domain"] = "synthetic"
    elif domain == "real":
        records = _real_records(real_ds, split=split)
    else:
        raise ValueError(f"Unsupported domain: {domain!r}")

    return _select_real_records(records, max_samples=max_samples)


def main() -> None:
    """Entry point for generating a preprocessed split cache."""
    args = parse_args()
    img_size = (int(args.img_size[0]), int(args.img_size[1]))

    records = load_records(
        data_root=args.data_root,
        domain=args.domain,
        split=args.split,
        max_samples=args.max_samples,
    )

    cache_dir = get_split_cache_dir(
        cache_root=args.cache_root,
        source_domain=args.domain,
        split=args.split,
        img_size=img_size,
    )

    build_split_cache(
        records=records,
        output_dir=cache_dir,
        img_size=img_size,
        max_samples=args.max_samples,
        chunk_size=args.chunk_size,
        overwrite=args.overwrite,
        data_root=args.data_root,
        source_domain=args.domain,
        log_every=args.log_every,
    )


if __name__ == "__main__":
    main()

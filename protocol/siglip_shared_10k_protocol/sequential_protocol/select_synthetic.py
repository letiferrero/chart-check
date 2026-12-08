"""Recreate the same synthetic subset using metadata only and Python's stdlib.

No images are copied or decoded. Original partitions are never modified.
"""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

SEED = "misviz-sequential-10k-v1"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def rank(value):
    return hashlib.sha256((SEED + "\n" + value).encode()).hexdigest(), value


def normalize(rows):
    result = []
    for row in rows:
        path = row["image_path"]
        if not isinstance(path, str) or not path.startswith("png/") or ".." in Path(path).parts:
            raise ValueError(f"Unexpected image identifier: {path!r}")
        result.append(dict(image_id=path, original_split=row["split"],
                           misleader=sorted(row["misleader"]),
                           chart_type=sorted(row["chart_type"]),
                           table_id=str(row["table_id"])))
    result.sort(key=lambda row: row["image_id"])
    if len({row["image_id"] for row in result}) != len(result):
        raise ValueError("Duplicate metadata image identifiers.")
    return result


def stratum(row):
    return canonical([row["misleader"], row["chart_type"]])


def quotas(groups, size):
    """Integer proportional allocation; deterministic largest-remainder ties."""
    total = sum(len(rows) for rows in groups.values())
    if not 0 < size <= total:
        raise ValueError(f"Requested size must be between 1 and {total}.")
    result = {key: size * len(rows) // total for key, rows in groups.items()}
    order = sorted(groups, key=lambda key: (-(size * len(groups[key]) % total), key))
    for key in order[:size - sum(result.values())]:
        result[key] += 1
    return result


def select(metadata, policy, size=10000):
    """Preserve joint label/chart proportions and spread draws across tables."""
    rows = normalize(metadata)
    if digest(rows) != policy["metadata_semantic_sha256"]:
        raise ValueError("Metadata differ from the audited release. Do not silently resample.")
    if policy["selection_version"] != SEED:
        raise ValueError("Selection policy version differs from this script.")
    train = [row for row in rows if row["original_split"] == "train"]
    excluded = set(policy["excluded_duplicate_ids"])
    if not excluded <= {row["image_id"] for row in train}:
        raise ValueError("Duplicate exclusion IDs do not belong to synthetic train.")
    eligible = [row for row in train if row["image_id"] not in excluded]
    groups = collections.defaultdict(list)
    for row in eligible:
        groups[stratum(row)].append(row)
    allocation = quotas(groups, size)
    selected = []
    for key in sorted(groups):
        tables = collections.defaultdict(list)
        for row in groups[key]:
            tables[row["table_id"]].append(row)
        table_order = sorted(tables, key=lambda table: rank(key + "\n" + table))
        for table in table_order:
            tables[table].sort(key=lambda row: rank(row["image_id"]))
        # Take one image per table before taking a second, within each stratum.
        ordered = []
        depth = 0
        while len(ordered) < allocation[key]:
            for table in table_order:
                if depth < len(tables[table]):
                    ordered.append(tables[table][depth])
                    if len(ordered) == allocation[key]:
                        break
            depth += 1
        selected.extend(ordered)
    selected.sort(key=lambda row: row["image_id"])
    if len(selected) != size or len({row["image_id"] for row in selected}) != size:
        raise ValueError("Subset size or uniqueness check failed.")
    for row in selected:
        row.update(source="synthetic", split="train", is_misleading=int(bool(row["misleader"])))
    return selected


def write_outputs(selected, out):
    out.mkdir(parents=True, exist_ok=True)
    text = "".join(canonical(row) + "\n" for row in selected)
    (out / "synthetic_train_10k.jsonl").write_text(text, encoding="utf-8")
    with (out / "synthetic_train_10k_ids.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["image_id"])
        writer.writerows([row["image_id"]] for row in selected)
    checksum = hashlib.sha256(text.encode()).hexdigest()
    (out / "manifest.sha256").write_text(checksum + "  synthetic_train_10k.jsonl\n")
    print(f"Selected images: {len(selected):,}")
    print(f"Manifest SHA-256: {checksum}")
    print(f"Outputs: {out.resolve()}")
    print("No image files were copied or modified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True, help="Original misviz_synth.json")
    parser.add_argument("--policy", type=Path, default=Path(__file__).with_name("selection_policy.json"))
    parser.add_argument("--output", type=Path, default=Path("sequential_protocol"))
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text())
    policy = json.loads(args.policy.read_text())
    selected = select(metadata, policy)
    expected = policy.get("expected_manifest_sha256")
    actual = hashlib.sha256("".join(canonical(row) + "\n" for row in selected).encode()).hexdigest()
    if expected and actual != expected:
        raise ValueError("Selected manifest differs from the shared reference.")
    write_outputs(selected, args.output)


if __name__ == "__main__":
    main()

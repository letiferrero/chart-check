"""Build and audit the proposed shared subset from previously audited pixels.

This analysis does not train a model, inspect real test predictions, or change raw data.
The image audit is an existing local exact-pixel audit, not a new perceptual audit.
"""
import collections
import csv
import hashlib
import json
from pathlib import Path

from select_synthetic import SEED, canonical, digest, normalize, rank, select, write_outputs

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
META = ROOT / "chart-check/data/raw/metadata/misviz_synth.json"
AUDIT = ROOT / "chart-check/reports/synthetic_image_audit.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def counts(rows):
    return collections.Counter(label for row in rows for label in row["misleader"])


def main():
    metadata = json.loads(META.read_text())
    rows = normalize(metadata)
    audit = {row["image_path"]: row for row in json.loads(AUDIT.read_text())}
    assert set(audit) == {row["image_id"] for row in rows}
    assert all(row["status"] == "ok" for row in audit.values())
    train = [row for row in rows if row["original_split"] == "train"]
    validation = [row for row in rows if row["original_split"] == "val"]
    assert len(train) == 46164 and len(validation) == 1858
    by_pixel = collections.defaultdict(list)
    for row in train:
        by_pixel[audit[row["image_id"]]["pixel_sha256"]].append(row)
    excluded = []
    for group in by_pixel.values():
        # A conflicting annotation must be investigated, never silently discarded.
        assert len({tuple(row["misleader"]) for row in group}) == 1
        ordered = sorted(group, key=lambda row: rank(row["image_id"]))
        excluded.extend(row["image_id"] for row in ordered[1:])
    policy = dict(selection_version=SEED, metadata_semantic_sha256=digest(rows),
                  metadata_file_sha256=sha(META), audit_file_sha256=sha(AUDIT),
                  requested_size=10000, excluded_duplicate_ids=sorted(excluded),
                  duplicate_policy="Keep one SHA-256-ranked representative per exact pixel hash in original train.",
                  allocation="Proportional label-set x chart-type strata after exact deduplication; largest remainders.",
                  diversity="Round-robin across table_id within each stratum before repeating a table.",
                  limitations="No new perceptual near-duplicate analysis. Table diversity is metadata-based, not proof of visual representativeness.")
    selected = select(metadata, policy)
    expected = hashlib.sha256("".join(canonical(row) + "\n" for row in selected).encode()).hexdigest()
    policy["expected_manifest_sha256"] = expected
    (OUT / "selection_policy.json").write_text(json.dumps(policy, indent=2) + "\n")
    write_outputs(selected, OUT / "manifests")
    excluded_set = set(excluded)
    eligible = [row for row in train if row["image_id"] not in excluded_set]
    selected_ids = {row["image_id"] for row in selected}
    val_ids = {row["image_id"] for row in validation}
    selected_pixels = {audit[row["image_id"]]["pixel_sha256"] for row in selected}
    val_pixels = {audit[row["image_id"]]["pixel_sha256"] for row in validation}
    selected_tables = {row["table_id"] for row in selected}
    val_tables = {row["table_id"] for row in validation}
    assert len(selected_pixels) == 10000
    assert not selected_ids & val_ids
    assert not selected_pixels & val_pixels
    assert not selected_tables & val_tables
    # Membership and output bytes must not depend on metadata input order.
    assert select(list(reversed(metadata)), policy) == selected
    # Verify that a different metadata release is refused rather than re-sampled.
    changed = metadata[:-1]
    try:
        select(changed, policy)
    except ValueError:
        pass
    else:
        raise AssertionError("Changed metadata should be rejected.")
    labels = sorted(counts(train))
    (OUT / "labels.json").write_text(json.dumps(labels, indent=2) + "\n")
    support = []
    for label in labels + ["NO_ISSUE"]:
        record = {"category": label}
        for name, values in [("original_train", train), ("unique_train", eligible),
                             ("selected_10k", selected), ("synthetic_validation", validation)]:
            record[name] = sum((not row["misleader"]) if label == "NO_ISSUE"
                               else label in row["misleader"] for row in values)
        support.append(record)
    with (OUT / "category_support.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(support[0]))
        writer.writeheader(); writer.writerows(support)
    charts = sorted({chart for row in train for chart in row["chart_type"]})
    chart_support = []
    for chart in charts:
        chart_support.append(dict(chart_type=chart, **{
            name: sum(chart in row["chart_type"] for row in values)
            for name, values in [("original_train", train), ("unique_train", eligible), ("selected_10k", selected)]}))
    with (OUT / "chart_type_support.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(chart_support[0]))
        writer.writeheader(); writer.writerows(chart_support)
    naive = sorted(train, key=lambda row: rank(row["image_id"]))[:10000]
    summary = dict(original_train=len(train), unique_pixel_train=len(eligible),
                   duplicate_records_removed=len(excluded), selected=len(selected),
                   selected_misleading=sum(bool(row["misleader"]) for row in selected),
                   selected_clean=sum(not row["misleader"] for row in selected),
                   selected_unique_pixels=len(selected_pixels),
                   original_train_unique_tables=len({row["table_id"] for row in train}),
                   selected_unique_tables=len(selected_tables),
                   naive_hash_sample_unique_pixels=len({audit[row["image_id"]]["pixel_sha256"] for row in naive}),
                   naive_hash_sample_unique_tables=len({row["table_id"] for row in naive}),
                   selected_min_category_support=min(counts(selected).values()),
                   selected_categories=len(counts(selected)),
                   synthetic_validation=len(validation),
                   selected_validation_shared_ids=len(selected_ids & val_ids),
                   selected_validation_shared_pixels=len(selected_pixels & val_pixels),
                   selected_validation_shared_table_ids=len(selected_tables & val_tables),
                   original_training_multilabel_images=sum(len(row["misleader"]) > 1 for row in train),
                   selected_manifest_sha256=expected,
                   metadata_order_invariance_verified=True,
                   different_metadata_rejected=True,
                   real_splits_modified=False, models_trained=False,
                   note="Exact pixel hashes reused from the saved local image audit. No claim of perceptual deduplication.")
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

# Reproducible 10k synthetic training subset

This package contains identifiers and metadata, **not images or model weights**.
It is a proposed shared input for synthetic-to-real sequential training, not a
completed training experiment or a claim that this is the optimal subset.

## Use exactly the same images without duplicating them

Option A: use `manifests/synthetic_train_10k.jsonl` directly. Each row identifies
an image in the original synthetic release. Resolve `image_id` relative to the
directory containing `png/`, usually the extracted `vis_output/` directory.
The CSV provides the same ordered IDs without annotations.

Option B: regenerate the identical manifest from the original metadata:

```python
from pathlib import Path
import subprocess
import sys

# Change these two locations for your own machine or notebook server.
PACKAGE = Path("/path/to/sequential_protocol")
METADATA = Path("/path/to/misviz_synth.json")

# Python's standard library is sufficient: no TensorFlow/PyTorch installation.
subprocess.run([
    sys.executable, str(PACKAGE / "select_synthetic.py"),
    "--metadata", str(METADATA),
    "--policy", str(PACKAGE / "selection_policy.json"),
    "--output", str(PACKAGE / "regenerated"),
], check=True)
```

The script selects existing image IDs; it does not generate, copy or alter images.
Every teammate still needs access to the original images on their own runtime.
No additional image folder needs to be uploaded to shared Drive. The package can
also be attached directly to Slack.

Expected manifest SHA-256:

`89d9310cf540f18fc3bb9f69b2076c08e7e50846816a54e58e4ca894cc7d3bcf`

The script verifies the metadata release semantically, so reordering or reformatting
the original JSON does not change membership. A different release is rejected.
Deterministic SHA-256 ranking avoids dependence on Python/NumPy random generator
versions. Keep `selection_policy.json` with the script: it records exclusions
derived from the existing pixel audit and the expected output checksum.

## Read the manifest in a Keras notebook

```python
import json
from pathlib import Path
import pandas as pd

# Use this ordered frame instead of independently sampling 10k images.
PACKAGE = Path("/path/to/sequential_protocol")
IMAGE_ROOT = Path("/path/to/vis_output")  # contains the png/ directory
train_frame = pd.read_json(
    PACKAGE / "manifests/synthetic_train_10k.jsonl", lines=True,
)
categories = json.loads((PACKAGE / "labels.json").read_text())
train_frame["local_path"] = train_frame["image_id"].map(
    lambda image_id: str(IMAGE_ROOT / image_id)
)
missing = [path for path in train_frame["local_path"] if not Path(path).is_file()]
assert not missing, f"Missing local images, for example: {missing[:3]}"

# Build the binary target and the twelve independent category targets.
y_binary = train_frame["is_misleading"].to_numpy(dtype="float32")
y_categories = pd.DataFrame([
    [float(category in labels) for category in categories]
    for labels in train_frame["misleader"]
]).to_numpy(dtype="float32")
assert y_categories.shape == (10000, 12)
assert ((y_categories.sum(axis=1) > 0) == y_binary).all()
```

Explanation: this only loads shared image membership and constructs targets. Feed
the local image paths to the existing `tf.data` pipeline. Use the architecture's
correct image preprocessing. File names, table IDs and annotation columns are
for lookup/analysis only and must never be model input features. Do not copy the
conditional weighted loss from the earlier experiments into this proposed
unweighted experiment.

## Selection method and measured composition

1. Use only the original synthetic `train` partition (46,164 records).
2. The saved pixel audit identifies 44,910 distinct training images. Keep one
   deterministic representative for each exact pixel hash. No conflicting
   duplicate category labels were found. The 1,254 exclusions are in the policy.
3. Allocate 10k slots proportionally across joint category-set and chart-type
   strata, using exact integer largest-remainder allocation. No rare-class
   balancing or oversampling is introduced in this first candidate.
4. Within each stratum, draw across table IDs before taking additional variants
   from the same table. SHA-256 provides deterministic ordering and tie-breaking.
5. Save IDs, targets, strata metadata and a checksum.

Measured results: 10,000 distinct pixel images; 6,116 misleading and 3,884 clean;
6,932 distinct source tables; all twelve categories retained. Category support
ranges from 72 (truncated axis) to 1,581 (inconsistent tick intervals). This
preserves imbalance rather than claiming the rare categories are sufficiently
represented for every purpose. See `category_support.csv` and
`chart_type_support.csv` for exact counts.

Against the original synthetic validation partition (1,858 records), the selected
subset shares zero image IDs, zero exact pixel hashes and zero table IDs. The
validation partition itself is unchanged, including any duplicates already
inside that original partition.

This is a metadata-stratified, exact-deduplicated candidate. No new perceptual
near-duplicate analysis was performed; table diversity does not prove visual or
semantic representativeness. Synthetic training annotations contain at most
one issue per image, although the real task and model outputs remain multilabel.

## Real data and experiment boundaries

This package does not create or replace real splits. Reuse the already saved
real-only manifest: 1,708 training, 395 usable validation, and 500 test records.
The original real validation has 396 records; the established exclusion removes
original validation index 34. Sharing that small CSV/JSONL is sufficient; do not
upload another copy of the real images. Matching counts without matching IDs is
not enough for a controlled comparison.

Stage 1 should use these synthetic training IDs and original synthetic validation.
Stage 2 should start from the selected stage-1 weights and use the fixed real
training/validation IDs. Do not restart stage 2 from the original base weights.
Keep the real test fixed and do not use test results to tune selection or training.
No model was trained by this package.

## Audit provenance

`analyze_selection.py` is the maintainer's analysis script. It uses the original
metadata and the saved local pixel audit; teammates do not need that 21 MB audit
to reproduce the selection. Its analysis verifies exact uniqueness, synthetic
validation separation, input-order independence, and refusal of changed metadata.
The original metadata and audit SHA-256 values are recorded in the policy.

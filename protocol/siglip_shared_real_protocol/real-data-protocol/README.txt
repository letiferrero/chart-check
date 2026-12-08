EXACT SHARED REAL-DATA MANIFEST — SIGLIP / EFFICIENTNET / SCRATCH CNN

This is the actual saved manifest used for the real stage of our sequential
10k synthetic -> real experiment, not a newly generated split.

CONTENTS
real_manifest.jsonl: 2,603 real images with exact IDs, experiment split,
original dataset split/index, category annotations and binary targets.
labels.json: exact shared order of the 12 category outputs.
load_real_protocol.py: checks membership, annotations and targets, and provides
an optional TensorFlow/Keras image loader. No PyTorch is needed.
protocol.json / SHA256SUMS.json: provenance, counts and file-integrity checks.
No images, embeddings, weights or credentials are included.

EXACT COUNTS
train: 1,708; validation: 395 usable; test: 500.
The original validation has 396 images; real/validation/34 is already excluded.
Do not exclude row 34 of a newly shuffled dataframe; exclusion is by original ID.
Do not split, sample or reshuffle membership again. Training order may shuffle.

IMPORTANT COLUMN MEANINGS
split: our experiment assignment (train / validation / test).
original_split + original_index: locate the image in the original dataset.
image_id: stable identifier, e.g. real/train/0. It can belong to our TEST even
though its ID contains train: the ID preserves the ORIGINAL partition.
misleader: a list of zero or more category labels (multilabel, not softmax).
is_misleading: 1 if that list is nonempty, otherwise 0.
source: real.

HOW TO USE IN A NOTEBOOK
1. Unzip the package and keep its files together.
2. Install pandas, numpy, Pillow and datasets; TensorFlow for the optional loader.
3. Set PACKAGE to the extracted folder containing real_manifest.jsonl.
4. Set REAL_ROOT to the original real dataset saved with Hugging Face
   save_to_disk: either a DatasetDict or a folder with train/validation/test
   datasets. Use the same team snapshot; not a new random download/split.
5. Run:

import sys
from pathlib import Path
PACKAGE = Path('/path/to/real-data-protocol')
REAL_ROOT = Path('/path/to/real/hf_dataset')
sys.path.insert(0, str(PACKAGE))
from load_real_protocol import load_protocol, make_tf_dataset
protocol = load_protocol(PACKAGE, REAL_ROOT)
train_frame = protocol['frames']['train']
val_frame = protocol['frames']['validation']
test_frame = protocol['frames']['test']
y_train_binary = protocol['targets']['train']['binary']  # shape (1708, 1)
y_train_categories = protocol['targets']['train']['issues']  # shape (1708, 12)

# Optional Keras-compatible tf.data, using YOUR architecture's preprocessing:
# def preprocess(image): ... return a float32 NumPy array with fixed H,W,3
# train_ds = make_tf_dataset(protocol, 'train', preprocess, (224,224,3),
#                            batch_size=32, shuffle=True)
# val_ds = make_tf_dataset(protocol, 'validation', preprocess, (224,224,3),
#                          batch_size=32, shuffle=False)
# test_ds = make_tf_dataset(protocol, 'test', preprocess, (224,224,3),
#                           batch_size=32, shuffle=False)

The loader checks ALL row annotations without decoding test images. Test images
are decoded only when you iterate a test dataset. It never creates a new split.
It composites transparency onto white but leaves resizing/normalization to your
preprocess function: EfficientNet, SigLIP and scratch CNN require different
preprocessing. Model output names are binary and issues in the optional loader.

This package defines data membership and targets, NOT a new training loss or
architecture. Retain the agreed two-stage experiment. Our sequential experiment
used unweighted binary BCE plus category BCE only on ground-truth misleading
images; simply applying category BCE to every image is a different objective.
No class weighting, oversampling or random augmentation in the first experiment.

Validation selects checkpoints. Do not select thresholds/checkpoints using test.
This package supplies the real stage; keep the previously shared 10k synthetic
training manifest and original synthetic val (1,858) for stage 1.

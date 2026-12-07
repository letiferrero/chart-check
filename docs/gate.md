# Chart gate: "is this a chart?" before the classifier

The classifiers answer "is this chart misleading?" for **any** picture, so a
photo of a cat or a scanned letter gets issue scores too. The chart gate
answers a simpler question first: **is the upload a chart?** If not, the API
answers "This doesn't look like a chart" and shows no scores.

- Code: `src/chart_check/gate/` (training) and `src/chart_check/api/gate.py` (serving).
- Off by default: the API behaves exactly as before until `CHART_GATE_PATH` is set.

## How it decides

1. **Embedding.** The upload goes through the same pinned SigLIP base the
   deployed classifier uses (`google/siglip-base-patch16-384`, revision
   `41aec1c83b32e0a6fca20ad88ba058aa5b5ea394`), frozen, with its *original*
   weights: white background, official 384-pixel processor, 12 encoder blocks,
   post-layernorm, attention-pooling head → one 768-number vector.
2. **Head.** A logistic regression on the L2-normalised vector gives a chart
   score in [0, 1]. Balanced class weights; C chosen on validation (fewest
   false accepts at the target false-reject rate).
3. **Threshold.** Set on the **validation** split so that at most 1 % of the
   validation **real** Misviz charts are rejected (`--target-frr 0.01`): with n
   charts, at most floor(0.01 × n) may score below it. Upload accepted when
   `chart_score >= threshold`. The test split is used only for the report.
4. **Rung 0.** A zero-shot baseline with SigLIP's own text prompts ("a chart",
   "a bar chart", "a line chart", "a pie chart", "a graph of data" against "a
   photo", "a document", "a table", "a page of text") gets the same threshold
   rule, so the report shows what the trained head adds.

### Shared prefix with the SigLIP classifier

The SigLIP classifier fine-tunes only blocks 10–11; blocks 0–9 keep the
original weights. So when the request's model is the SigLIP classifier, the
API computes the frozen prefix (patch embeddings + blocks 0–9) **once**: the
gate runs its own copies of the original blocks 10–11 + pooling head on it
(`GateRuntime.embed_from_prefix`), and the classifier runs its fine-tuned
tail on the same tokens. The gate then costs about a sixth of a SigLIP pass.
For the EfficientNet models, the gate runs the full frozen SigLIP tower.
`tests/test_gate.py` checks that both paths give the same vector.

Memory: the gate keeps its own copy of the SigLIP vision tower (~370 MB in
float32), because the classifier's copy has fine-tuned blocks 10–11.

## Data

Positives are charts, negatives everything else. Every source assigns
train / val / test (70 / 15 / 15) from a hash of a **group** key, the same on
every machine:

| source | label | where from | licence / terms | group (split key) | default count |
|---|---|---|---|---|---:|
| `misviz_real` | chart | Arrow `real/` split `track2_train` (`--real-split`) | Misviz, UKP Lab: annotations CC BY-SA 4.0; images belong to their websites, academic use only | near-duplicate `group` | all (2,077) |
| `misviz_synth` | chart | Arrow `synth_13855/train` | Misviz-synth, CC BY-SA 4.0 | `table_id` | 3,000 |
| `chartqa` (opt-in) | chart | HF `HuggingFaceM4/ChartQA` train | **GPL-3.0**: training only, never redistributed; never in val/test | — (train only) | 0 |
| `imagenet` | not | HF `ILSVRC/imagenet-1k` validation | **gated**: accept the ImageNet terms (non-commercial research/education, no redistribution) | picture | 10,000 |
| `imagenette` (fallback) | not | HF `Multimodal-Fatima/Imagenette_train` | Imagenette (fast.ai, Apache-2.0), ImageNet photos: ImageNet terms apply | picture | — |
| `rvl_cdip` | not | HF `dvgodoy/rvl_cdip_mini` | RVL-CDIP (IIT-CDIP / Legacy Tobacco Documents): research use, no redistribution | picture | 2,500 |
| `tables` | not | Misviz-synth CSV data tables, drawn with matplotlib | CC BY-SA 4.0 (data); drawn here | `table_id` | 2,000 |
| `text_pages` | not | generated pages of text (words from the tables) | drawn here | page | 500 |

Rules that keep the numbers honest:

- **The classifier's test charts are never used.** Real charts come only from
  the classifier's training split; a split named `*test*` or `all` is refused,
  and every row of a track split must be marked `train` in `t1`/`t2`. If your
  classifier trained on another split, pass it with `--real-split`.
- **Near-duplicates stay together**: real charts are split by Misviz's
  near-duplicate `group`.
- **A table and its charts stay together**: rendered tables and synthetic
  charts both use the data table id, so a table is never in train while its
  charts are in test.
- **No padding shortcut**: the Arrow pictures are padded to white squares;
  the padding is trimmed (uploads are not padded), and every source is stored
  as JPEG, long side ≤ 640 px, so neither borders nor compression tell
  sources apart.
- **RVL-CDIP classes that can hold charts are left out**: presentation,
  scientific report, scientific publication, budget, news article and
  advertisement. Kept: letter, form, email, handwritten, specification, file
  folder, invoice, questionnaire, resume, memo.
- **ImageNet classes that can show a chart are left out**: web site, screen,
  monitor, television, oscilloscope.

### ImageNet access

`ILSVRC/imagenet-1k` is gated. Once per account: open
<https://huggingface.co/datasets/ILSVRC/imagenet-1k>, accept the terms, then
log in on the machine (`uv run hf auth login`, or set `HF_TOKEN` in the
environment). Never write the token in a file of the repository. Without
access the build logs a warning and uses the Imagenette fallback (10 easy
classes, about 9,500 photos); `--imagenet-fallback none` fails instead.

If a Hub download stalls (seen once with the Xet transfer), stop the build
and run it again with `HF_HUB_DISABLE_XET=1`: finished sources are skipped,
downloaded files are reused.

Why not other mirrors: `frgfm/imagenette` and `aharley/rvl_cdip` are
script-based datasets, which `datasets` 4+ no longer runs; `chainyo/rvl-cdip`
(full RVL-CDIP) is sorted by class in 270 MB row groups, so a sample of a few
classes would download gigabytes. Hub sources (`HubParquet`) download the
parquet files into the Hugging Face cache one at a time, only as many as the
limit needs, read their row groups in a seeded random order and take an
equal share per class, because these datasets are sorted by class. Disk:
about 1.1 GB for Imagenette, 0.4 GB for RVL-CDIP Mini, 1.5–2 GB for 10,000
ImageNet validation photos; `uv run hf cache rm dataset/<repo id>` frees it afterwards.

## Build, train, evaluate

Install the training extras once (scikit-learn; serving does not need them):

```bash
uv sync --group gate
```

Data on the machine: a copy of the Arrow datasets
(`gs://charts_project/data-chart-check/arrow`, folders `real/` and
`synth_13855/`) and of the Misviz-synth data tables
(`gs://charts_project/data-chart-check/extracted/data/misviz_synth/vis_output/data_tables/`).
They default to `data/arrow` and `data/misviz_synth/vis_output/data_tables`.
The data tables folder is large (57,665 CSV files, 3.9 GB) and the gate
draws only 2,000 tables and the words of 500 text pages: a few thousand
files are enough, e.g.
`gcloud storage ls gs://charts_project/data-chart-check/extracted/data/misviz_synth/vis_output/data_tables/ | shuf -n 3000 --random-source=<(yes) | gcloud storage cp -I data/misviz_synth/vis_output/data_tables/`.

**Full gate on a GPU (Vertex AI Workbench)**, ~20,000 pictures:

```bash
gcloud storage cp -r gs://charts_project/data-chart-check/arrow data/
gcloud storage cp -r gs://charts_project/data-chart-check/extracted/data/misviz_synth/vis_output/data_tables \
    data/misviz_synth/vis_output/
uv run hf auth login                      # once, after accepting the ImageNet terms
uv run --group gate python -m chart_check.gate all --out data/gate --device cuda --batch-size 64
```

Defaults: all 2,077 real training charts, 3,000 synthetic, 10,000 ImageNet,
2,500 RVL-CDIP, 2,000 tables, 500 text pages. Add `--chartqa 3000` for more
varied charts (GPL-3.0, training only).

**Small run on a laptop CPU** (a few minutes; small-sample numbers):

```bash
uv run --group gate python -m chart_check.gate all --out data/gate \
    --real 200 --synth 100 --imagenet 300 --rvl 150 --tables 150 --text 50
```

The steps can also run one by one: `build` (pictures + manifests), `embed`
(SigLIP vectors, resumable: an interrupted run continues), `fit` (head,
threshold, zero-shot baseline), `evaluate` (`report.md`, `report.json`). A
built source is not rebuilt unless `--force`.

Work folder (`data/` is ignored by Git: never commit pictures, embeddings or weights):

```text
data/gate/
├── images/<source>/<id>.jpg
├── manifest/<source>.jsonl, <source>.source.json
├── embeddings/meta.json, <source>/part-00000.npz
├── gate/gate.npz, gate.json     ← the trained gate (a few kB)
├── zero_shot.npz
└── report.md, report.json
```

## Serving

`gate.npz` holds the weights, the threshold and the metadata (embedder model
and revision, sources and licences, counts, threshold rule, selection);
`gate.json` is the same metadata, readable. The API needs only `gate.npz` and
numpy. Intended public location, once reviewed:
`gs://charts_models/gate/gate.npz`, read as
`https://storage.googleapis.com/charts_models/gate/gate.npz` (not uploaded by
this change).

```bash
CHART_GATE_PATH=data/gate/gate/gate.npz \
  uv run uvicorn chart_check.api.main:app --port 8001
# or CHART_GATE_PATH=https://storage.googleapis.com/charts_models/gate/gate.npz
```

`CHART_GATE_PATH` takes a local path, a `gs://` address or an `https://` link
(downloaded into the models cache like the models). A wrong value stops the
API at startup. `/health` then also returns `chart_gate`.

Responses (with the gate on):

- Chart: the usual response plus `is_chart: true`, `chart_score`, `gate_version`.
- Not a chart: `is_chart: false`, `chart_score`, `gate_version`, `message`
  ("This doesn't look like a chart..."), `issue_scores: []`, `warnings: []`, no
  binary decision. The website shows the message instead of the scores.
- If the gate itself fails at run time, the upload is classified as before
  and the error is logged (the gate is a filter, not the product).
- The mock (no model at all) is not gated.

## Results

Full run of 2026-12-05 on a 24 GB GPU (RTX A5000, torch 2.14.1), the
"full gate" command above with the defaults: 19,466 pictures, Imagenette
fallback (no ImageNet access on that account), threshold set on 287
validation real charts for 1 % false rejects. 18.5 minutes in all: about
9 downloading and drawing pictures, 9 embedding them, under a minute to fit
and evaluate.
Gate file `chart-gate-20261205` (26 kB).

Test split (2,876 pictures, never used for fitting or the threshold),
errors / pictures (95 % interval):

| source | trained head (threshold 0.766) | zero-shot prompts (threshold 0.723) |
|---|---|---|
| misviz_real, false rejects | 1 / 316 = 0.3 % (0.1–1.8 %) | 2 / 316 = 0.6 % (0.2–2.3 %) |
| misviz_synth, false rejects | 0 / 421 (0–0.9 %) | 0 / 421 (0–0.9 %) |
| imagenette, false accepts | 0 / 1,372 (0–0.3 %) | 7 / 1,372 = 0.5 % (0.2–1.0 %) |
| rvl_cdip, false accepts | 0 / 397 (0–1.0 %) | 2 / 397 = 0.5 % (0.1–1.8 %) |
| tables, false accepts | 0 / 296 (0–1.3 %) | **251 / 296 = 85 %** (80–88 %) |
| text_pages, false accepts | 0 / 74 (0–4.9 %) | 0 / 74 (0–4.9 %) |
| ROC-AUC | 1.000 | 0.995 |

- The trained head turns away every non-chart in the test split and rejects
  1 real chart in 316. Zero-shot prompts handle photos and documents but take
  most tables for charts: the trained head is what the gate is for.
- These are Misviz-like charts and easy negatives (10 Imagenette classes,
  scanned documents, plain tables): see Limitations before trusting the
  rates on real uploads.
- An earlier CPU trial (950 pictures, threshold on 29 validation charts)
  gave the same picture with wide intervals: 2 / 25 real charts rejected,
  0 false accepts, zero-shot 24 / 26 tables accepted.
- Cost on a laptop CPU (4 cores): SigLIP classifier alone 1.33 s per
  picture, with the gate on the shared prefix 1.48 s (+11 %); a full frozen
  SigLIP pass (the EfficientNet case) is 1.26 s. Shared-prefix and full-pass
  scores are identical (difference 0.0 on the three test pictures).

## Limitations

- **Threshold = a validation estimate.** "1 % false rejects" holds on the
  validation real charts; on new uploads it can be higher, more so for charts
  unlike Misviz (dashboards, hand-drawn charts, photos of a chart on a screen
  or on paper).
- **Not calibrated.** `chart_score` ranks pictures; it is not a probability.
- **Borderline pictures.** Infographics, maps, tables with sparklines,
  diagrams and slides with a small chart can go either way; the gate was not
  trained on them.
- **Imagenette is easy.** Without ImageNet access the photo negatives are 10
  classes; false accepts on other photos can be higher than reported.
- **Same base as the classifier.** The gate depends on the pinned SigLIP
  revision; a gate file for another revision is refused at load.

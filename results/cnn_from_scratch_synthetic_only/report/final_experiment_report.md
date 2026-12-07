# Chart Check

## Version 1 — Synthetic-Only CNN

### Final Experimental Report

## 1. Objective

This experiment evaluates the generalization of a CNN
trained exclusively on synthetic chart images to an
independent real-chart test set.

Version 1 is the historical synthetic-training checkpoint
of Version 3, before any real-data fine-tuning.

It is not a newly trained model.

The original checkpoint selected by synthetic-validation
binary macro F1 was restored and evaluated without
additional training, real-data adaptation, checkpoint
reselection or threshold optimization.

## 2. Experimental Design

| Version | Synthetic training images | Real training images |
|---|---:|---:|
| V1 — Synthetic Only | 10000 | 0 |
| V2 — Real Only | 0 | 1708 |
| V3 — Synthetic to Real | 10000 | 1708 |

All three versions use the same CNN architecture and
are evaluated on the same 500 real test images.

Ordered image IDs, ground-truth targets, category order
and preprocessed image fingerprints were verified to
match exactly across the three experiments.

## 3. Historical Training Provenance

- Architecture: Enhanced CNN from scratch.
- Total parameters: 4,884,077.
- Trainable parameters: 4,880,109.
- Non-trainable parameters: 3,968.
- Synthetic training images: 10,000.
- Synthetic validation images: 1,858.
- Optimizer: Adam.
- Learning rate: 0.001.
- Batch size: 32.
- Random seed: 42.
- Completed epochs: 50.
- Selected epoch: 46.
- Patience: 20.
- Selection metric: synthetic-validation binary macro F1.
- Historical training duration: approximately 111.66 minutes.
- New training epochs: zero.

The original loss combines unweighted binary BCE on all
training images with unweighted multilabel category BCE
on ground-truth misleading images only.

No class weighting, oversampling or random augmentation
was used.

## 4. Common Test Protocol

The official real experimental test split contains:

- 500 images.
- 155 clean charts.
- 345 misleading charts.
- 46 charts with exactly two misleading categories.
- 395 positive category annotations.

The model receives 224 x 224 RGB float32 images normalized
to [0, 1], using aspect-ratio-preserving bilinear resizing
with antialiasing, white padding and transparency
composited onto white.

The binary and category logits are converted to
probabilities using independent sigmoid functions.

All discrete classification thresholds remain fixed at 0.5.

The evaluation protocol was frozen before test-image
preprocessing and inference.

## 5. Main Results

| version | experiment | binary_accuracy | binary_balanced_accuracy | binary_macro_f1 | binary_roc_auc | binary_average_precision | conditional_macro_f1 | conditional_micro_f1 | pipeline_macro_f1 | pipeline_micro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1 | Synthetic Only | 0.710000 | 0.558906 | 0.538143 | 0.619486 | 0.752790 | 0.055376 | 0.060332 | 0.037058 | 0.042497 |
| V2 | Real Only | 0.794000 | 0.753015 | 0.756145 | 0.852679 | 0.925956 | 0.055556 | 0.404643 | 0.052814 | 0.392283 |
| V3 | Synthetic to Real | 0.748000 | 0.694811 | 0.698847 | 0.776344 | 0.867429 | 0.077081 | 0.369384 | 0.072156 | 0.355200 |

Version 2 achieved the highest binary macro F1, balanced
accuracy, ROC AUC and average precision.

Version 3 achieved the highest conditional and pipeline
category macro F1.

Version 2 achieved the highest conditional and pipeline
category micro F1.

The synthetic-only model showed substantially weaker
binary discrimination and multilabel micro F1 on real
charts than either model trained using real images.

## 6. Synthetic-to-Real Generalization

| metric | synthetic_validation | real_test | absolute_change |
| --- | --- | --- | --- |
| binary_macro_f1 | 0.724362 | 0.538143 | -0.186219 |
| binary_roc_auc | 0.832409 | 0.619486 | -0.212923 |
| conditional_category_macro_f1 | 0.657655 | 0.055376 | -0.602279 |
| pipeline_category_macro_f1 | 0.623376 | 0.037058 | -0.586318 |

The observed performance deterioration is consistent
with limited cross-domain generalization.

However, synthetic validation and real testing represent
different populations. Their performance difference
cannot be attributed exclusively to domain shift.

The synthetic-only model classified 92 percent of real
test images as misleading, although the actual misleading
prevalence was 69 percent.

Its binary confusion matrix was:

| True class | Predicted clean | Predicted misleading |
|---|---:|---:|
| Clean | 25 | 130 |
| Misleading | 15 | 330 |

The model achieved 71 percent accuracy, only two
percentage points above an always-misleading classifier.

Its low specificity and high positive recall demonstrate
a strong tendency to predict the misleading class.

## 7. Category Classification

Version 1 achieved a conditional category macro F1 of
0.055376 and a conditional micro F1 of 0.060332.

Its conditional mean category ROC AUC was approximately
0.495611, indicating near-chance average discrimination.

The model substantially overpredicted inverted axis
and inappropriate item order while missing most
misrepresentation and truncated axis annotations.

Version 2 obtained non-zero conditional F1 for only
one of the twelve categories: misrepresentation.

Version 3 obtained non-zero conditional F1 for three
categories: 3d, inappropriate use of line chart and
misrepresentation.

Although Version 3 obtained higher category macro F1,
the paired confidence intervals for its advantage
over Version 2 included zero.

## 8. Ranking Metrics

| view | metric | V1 | V2 | V3 |
| --- | --- | --- | --- | --- |
| conditional | both_correct_at_2_on_exactly_two_labels | 0.043478 | 0.195652 | 0.173913 |
| conditional | hit_at_1 | 0.086957 | 0.466667 | 0.449275 |
| conditional | hit_at_2_any | 0.150725 | 0.663768 | 0.646377 |
| conditional | hit_at_2_any_on_exactly_two_labels | 0.239130 | 0.673913 | 0.652174 |
| pipeline | both_correct_at_2_on_exactly_two_labels | 0.043478 | 0.195652 | 0.152174 |
| pipeline | hit_at_1 | 0.075362 | 0.428986 | 0.411594 |
| pipeline | hit_at_2_any | 0.133333 | 0.605797 | 0.588406 |
| pipeline | hit_at_2_any_on_exactly_two_labels | 0.217391 | 0.565217 | 0.521739 |

Hit@1 measures whether the highest-ranked category
matches any ground-truth category.

Hit@2-any measures whether at least one of the two
highest-ranked categories matches a ground-truth
category.

The all-misleading-image variants use 345 images.

The exactly-two-label variants use 46 images.

Both@2 requires both predicted top-two categories
to match the two ground-truth categories.

Pipeline ranking counts binary false negatives as
ranking failures.

Stable sorting preserves the fixed category order
when scores are tied.

Undefined metrics are represented as null rather
than replaced with invented numerical values.

## 9. Paired Statistical Comparison

The analysis uses 5,000 paired, binary-class-stratified
bootstrap samples with seed 42.

The same resampled test indices are applied to all
three model versions.

### Binary Macro F1 Differences

| reference | candidate | observed_difference | ci_lower | ci_upper |
| --- | --- | --- | --- | --- |
| V1 | V2 | 0.218002 | 0.160341 | 0.274042 |
| V1 | V3 | 0.160704 | 0.103457 | 0.214926 |
| V2 | V3 | -0.057298 | -0.103226 | -0.011420 |

The paired percentile confidence intervals exclude zero
for all three binary macro F1 comparisons.

These intervals are exploratory and are not adjusted
for multiple comparisons.

### Exact McNemar Tests

| reference | candidate | candidate_corrected | candidate_degraded | accuracy_difference | mcnemar_exact_p_value | holm_adjusted_p_value |
| --- | --- | --- | --- | --- | --- | --- |
| V1 | V2 | 88 | 46 | 0.084000 | 0.000359 | 0.001078 |
| V1 | V3 | 72 | 53 | 0.038000 | 0.107031 | 0.107031 |
| V2 | V3 | 38 | 61 | -0.046000 | 0.026525 | 0.053050 |

After Holm correction across the three pairwise tests,
only the binary correctness difference between V1
and V2 meets the conventional 0.05 significance level.

McNemar tests assess paired binary correctness,
whereas the bootstrap analysis also assesses
nonlinear metrics such as macro F1.

## 10. Continuous Category Score Definitions

Two continuous pipeline score definitions are retained:

1. CNN hard-gated category scores:
   category probability multiplied by the binary
   threshold decision.

2. Original team soft-product scores:
   category probability multiplied by the continuous
   binary probability.

Their AP and ROC AUC values are reported separately.

Discrete classification metrics and ranking definitions
were cross-checked against the original team evaluator.

## 11. Limitations

- Each version represents one trained model, rather
  than multiple independent training seeds.

- Version 1 is the historical intermediate checkpoint
  of Version 3, not an independent training repetition.

- Version 2 and Version 3 use different learning rates
  during real-data training. Their comparison therefore
  does not isolate the causal effect of synthetic
  pretraining.

- Bootstrap intervals quantify test-sample uncertainty,
  not training-seed variability.

- Image-level bootstrap resampling assumes independent
  observations within binary-class strata.

- The additional statistical analysis is exploratory
  and was specified after observing the Version 1
  test results.

- Category support is highly imbalanced, and several
  categories have very few positive examples.

- The historical synthetic validation results are
  preserved from the original training run rather
  than regenerated in this experiment.

- Historical synthetic validation membership and
  pixel-level duplicate checks were not independently
  recomputed in this checkpoint-extraction notebook.

- The results must not be used to modify the frozen
  models, select alternative checkpoints or tune
  classification thresholds.

## 12. Conclusion

Under the evaluated configurations, training directly
on real chart images produced the strongest binary
classification performance.

Synthetic-only training showed limited transfer to
real charts, while subsequent real-data fine-tuning
substantially improved binary discrimination.

Sequential training achieved the highest category
macro F1, but its category-level advantage was not
statistically conclusive.

These results do not establish that synthetic
pretraining is inherently detrimental. They show
that the evaluated sequential configuration did not
outperform the evaluated real-only configuration
on the primary binary classification metric.

Further controlled experiments with matched
optimization settings and multiple random seeds
would be necessary to isolate the effect of
synthetic pretraining.

## 13. Reproducibility

Original checkpoint SHA-256:

`b6b5802fa17ae0b1ab855973d9f0c3868032da75ec700c96dd66813bc1aae7f1`

Restored model weights SHA-256:

`bee6aa79a885559ff060398bad917c24dd27dfa415b3c8a095d53e7f287fe89d`

Frozen evaluation protocol SHA-256:

`6b9e3f4cadc70d7464cac37da02e3ad6b65edb1b76b834bcdf2c27a846ece682`

Version 1 prediction cache SHA-256:

`1762be7bb38f09efab64d6af214e593f23053f4a56f1f23616c9e41a134f114d`

All numerical results, prediction caches, statistical
samples, figures, historical training records and
protocol definitions are preserved in the accompanying
artifact collection.

No additional training or model selection was performed.

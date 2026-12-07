# Chart Check

## CNN from Scratch: Real-Only Training and
## Comparison with Synthetic-to-Real Training

**Author:** Diogo Borges

**Experiment:** cnn_from_scratch_real_only

**Report generated:** 2026-12-07T13:29:29.121470+00:00

---

## 1. Research objective

This experiment evaluates a CNN trained exclusively
on real chart images and compares its performance
with the previously trained synthetic-to-real CNN.

The objective is to characterize differences in binary
misleading-chart detection, multilabel issue
classification, and category ranking.

The comparison is not a controlled causal estimate
of the isolated effect of synthetic pretraining.

## 2. Experimental protocol

Both models use the same CNN architecture with
4,884,077 parameters, including five convolutional
blocks, global average pooling, dense layers,
dropout, and 13 output logits.

The outputs consist of one binary logit and
12 multilabel issue logits.

Both models use an unweighted joint binary
cross-entropy objective:

- Binary BCE over all images.
- Category BCE averaged over the 12 categories
  and restricted to ground-truth misleading images.
- Equal contribution of the two loss components.
- Zero category contribution for all-clean batches.

The real-only model was initialized randomly using
seed 42. No synthetic images or pretrained weights
were used.

Both experiments use the same official real split:

- Training: 1,708 images.
- Validation: 395 images.
- Held-out comparison set: 500 images.

The excluded image real/validation/34 remains
excluded.

The preprocessing preserves image aspect ratio,
composites transparency against white, resizes
using bilinear interpolation with antialiasing,
pads to 224 x 224 with white, and produces
float32 RGB values in [0, 1].

The real-only model used Adam with learning rate
0.001, batch size 32, a maximum of 50 epochs,
and early-stopping patience of 20 epochs.

No class weighting, category weighting,
oversampling or data augmentation was applied.

The sequential model used learning rate 0.0001
during real fine-tuning, after 50 synthetic
training epochs.

## 3. Model selection and training

The real-only model completed 47 epochs and
2,538 optimizer updates.

Early stopping was triggered after 20 epochs
without improvement in validation binary macro F1.

The official checkpoint was selected at epoch 27.

The secondary category checkpoint at epoch 46
was retained for diagnostic purposes only.

Both models achieved the same selected validation
binary macro F1 of 0.7687353629976581.

The official real-only checkpoint was restored
before evaluation.

The checkpoint, threshold, preprocessing,
evaluation implementation and evaluation protocol
were frozen before held-out image materialization
and inference.

The classification threshold remained 0.5.

## 4. Held-out comparison integrity

The comparison uses the same 500 ordered images
for both models:

- 155 clean images.
- 345 misleading images.
- 46 images with exactly two issue labels.

The ordered image IDs, targets, category order
and preprocessed image fingerprints are identical.

Both official prediction caches were verified.

No additional inference was performed for the
comparative statistical analysis.

No checkpoint reselection, threshold optimization
or additional training was performed.

## 5. Binary classification results

| metric | sequential | real_only | difference_real_minus_sequential |
| --- | --- | --- | --- |
| accuracy | 0.748000 | 0.794000 | 0.046000 |
| balanced_accuracy | 0.694811 | 0.753015 | 0.058205 |
| precision | 0.806723 | 0.843750 | 0.037027 |
| recall | 0.834783 | 0.860870 | 0.026087 |
| specificity | 0.554839 | 0.645161 | 0.090323 |
| positive_f1 | 0.820513 | 0.852224 | 0.031711 |
| negative_f1 | 0.577181 | 0.660066 | 0.082885 |
| macro_f1 | 0.698847 | 0.756145 | 0.057298 |
| macro_precision | 0.704061 | 0.759713 | 0.055652 |
| macro_recall | 0.694811 | 0.753015 | 0.058205 |
| roc_auc | 0.776344 | 0.852679 | 0.076335 |
| average_precision | 0.867429 | 0.925956 | 0.058527 |
| matthews_correlation_coefficient | 0.398764 | 0.512685 | 0.113920 |
| brier_score | 0.189474 | 0.150658 | -0.038816 |
| true_negatives | 86.000000 | 100.000000 | 14.000000 |
| false_positives | 69.000000 | 55.000000 | -14.000000 |
| false_negatives | 57.000000 | 48.000000 | -9.000000 |
| true_positives | 288.000000 | 297.000000 | 9.000000 |
| total_errors | 126.000000 | 103.000000 | -23.000000 |

The real-only model achieved a binary macro F1
of 0.756145, compared with 0.698847 for the
sequential model.

The observed absolute improvement was
0.057298.

Real-only training also achieved higher accuracy,
balanced accuracy, ROC AUC, average precision,
specificity and Matthews correlation coefficient,
and a lower Brier score.

## 6. Paired error analysis

Of the 500 paired images:

- Both models correct: 336.
- Sequential only correct: 38.
- Real Only correct: 61.
- Both models incorrect: 65.

The real-only model produced 23 additional
correct classifications, reducing the total
number of errors from 126 to 103.

This corresponds to a relative error reduction
of 18.25%.

## 7. Exploratory statistical analysis

An exact two-sided McNemar test was applied
to the 99 discordant prediction pairs.

The resulting p-value was
0.0265251068.

The null hypothesis of equal marginal binary
classification error rates was rejected at
the nominal 0.05 significance level.

A paired stratified percentile bootstrap with
10,000 iterations and seed 42 was also performed.

The same sampled image indices were used for
both models in every iteration.

The observed binary class proportions were
preserved during resampling.

| metric | observed_difference | difference_ci_lower | difference_ci_upper | ci_excludes_zero |
| --- | --- | --- | --- | --- |
| binary_macro_f1 | 0.057298 | 0.010642 | 0.103486 | True |
| binary_roc_auc | 0.076335 | 0.037250 | 0.116841 | True |
| binary_accuracy | 0.046000 | 0.006000 | 0.084000 | True |
| binary_average_precision | 0.058527 | 0.028161 | 0.089882 | True |

The 95% confidence interval for the difference
in binary macro F1 was
[0.010642,
0.103486].

All four reported confidence intervals excluded
zero and favored the real-only model.

These analyses are exploratory and conditional
on the two fitted models.

No multiplicity correction was applied.

## 8. Multilabel category classification

| model | view | macro_f1 | micro_f1 | weighted_f1 | macro_AP | macro_ROC_AUC | exact_match_accuracy | categories_ever_predicted | zero_f1_categories |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sequential | conditional | 0.077081 | 0.369384 | 0.268936 | 0.174636 | 0.671085 | 0.272464 | 5 | 9 |
| Sequential | pipeline | 0.072156 | 0.355200 | 0.252446 | 0.130994 | 0.615645 | 0.444000 | 4 | 9 |
| Real Only | conditional | 0.055556 | 0.404643 | 0.266667 | 0.176104 | 0.706088 | 0.318841 | 1 | 11 |
| Real Only | pipeline | 0.052814 | 0.392283 | 0.253506 | 0.123864 | 0.619961 | 0.492000 | 1 | 11 |

The sequential model achieved higher conditional
and pipeline category macro F1.

However, the real-only model achieved higher
conditional and pipeline micro F1.

The real-only model predicted only one of the
12 categories at the fixed threshold:
misrepresentation.

The sequential model predicted five categories
in the conditional evaluation, three of which
achieved positive F1 scores.

This indicates broader thresholded category
coverage for the sequential model.

Nevertheless, both models exhibit substantial
limitations in minority-category classification.

The observed results are consistent with a
possible benefit of synthetic pretraining for
category diversity, but do not establish that
synthetic pretraining caused this difference.

## 9. Category ranking

| model | view | metric | numerator | denominator | rate |
| --- | --- | --- | --- | --- | --- |
| Sequential | conditional | hit1 | 155 | 345 | 0.449275 |
| Sequential | conditional | hit2_any_two_labels | 30 | 46 | 0.652174 |
| Sequential | conditional | both_at2_two_labels | 8 | 46 | 0.173913 |
| Sequential | conditional | recall_at2_two_labels | 38 | 92 | 0.413043 |
| Sequential | pipeline | hit1 | 142 | 345 | 0.411594 |
| Sequential | pipeline | hit2_any_two_labels | 24 | 46 | 0.521739 |
| Sequential | pipeline | both_at2_two_labels | 7 | 46 | 0.152174 |
| Sequential | pipeline | recall_at2_two_labels | 31 | 92 | 0.336957 |
| Real Only | conditional | hit1 | 161 | 345 | 0.466667 |
| Real Only | conditional | hit2_any_two_labels | 31 | 46 | 0.673913 |
| Real Only | conditional | both_at2_two_labels | 9 | 46 | 0.195652 |
| Real Only | conditional | recall_at2_two_labels | 40 | 92 | 0.434783 |
| Real Only | pipeline | hit1 | 148 | 345 | 0.428986 |
| Real Only | pipeline | hit2_any_two_labels | 26 | 46 | 0.565217 |
| Real Only | pipeline | both_at2_two_labels | 9 | 46 | 0.195652 |
| Real Only | pipeline | recall_at2_two_labels | 35 | 92 | 0.380435 |

The real-only model achieved higher observed
scores across all eight ranking metrics.

The conditional ranking evaluation uses raw
category probabilities on ground-truth
misleading images.

Pipeline ranking treats binary-negative
predictions as failures while retaining the
same eligible-image denominators.

Hit@1 is evaluated across all misleading images.

Hit@2 Any, Both@2 and Recall@2 are evaluated
only on images containing exactly two issues.

No statistical significance claims are made
for these ranking differences.

## 10. Scientific limitations

- The comparison uses a fixed held-out set previously evaluated by the Sequential model.
- Both models were selected using real validation binary macro F1, not held-out performance.
- Sequential used synthetic pretraining followed by real fine-tuning, while Real Only used random initialization and real training only.
- The real-stage learning rates differ: Sequential 0.0001; Real Only 0.001.
- Total training budgets differ: Sequential completed 50 synthetic and 50 real epochs; Real Only completed 47 real epochs.
- Observed differences cannot be causally attributed solely to synthetic pretraining.
- Only one trained model per experimental condition and one random seed were evaluated.
- Bootstrap intervals quantify held-out sampling uncertainty conditional on the two fitted models, not training-seed variability.
- Bootstrap resampling is paired and stratified by ground-truth binary class, conditioning on the observed class proportions.
- Image-level resampling assumes independent evaluation units; potential clustering among related charts is not modeled.
- McNemar's test evaluates paired binary classification errors, not macro F1 directly.
- Comparative statistical analyses are exploratory; no multiplicity correction has been applied.
- No threshold optimization, checkpoint reselection or additional training was performed after held-out evaluation.

## 11. Conclusion

Under the evaluated experimental configurations,
the real-only CNN demonstrated stronger binary
misleading-chart detection on the fixed held-out
comparison set.

The sequential CNN demonstrated broader
thresholded issue-category coverage and higher
category macro F1.

The real-only model nevertheless achieved
higher category micro F1 and better observed
top-k category ranking scores.

Neither model demonstrated satisfactory
classification performance across all 12
misleading-chart categories.

The findings highlight the distinction between
binary detection performance, category ranking
quality and thresholded multilabel classification.

Because the experiments differ in learning rate
and training budget, and use only one training
seed per condition, the observed differences
cannot be attributed solely to synthetic
pretraining.

## Appendix A. Per-category results

| model | view | category | support | predicted_support | precision | recall | f1 | AP | ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sequential | conditional | 3d | 71 | 15 | 0.333333 | 0.070423 | 0.116279 | 0.303998 | 0.624859 |
| Sequential | conditional | discretized continuous variable | 10 | 1 | 0.000000 | 0.000000 | 0.000000 | 0.088516 | 0.682687 |
| Sequential | conditional | dual axis | 15 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.119462 | 0.703232 |
| Sequential | conditional | inappropriate axis range | 5 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.121876 | 0.883529 |
| Sequential | conditional | inappropriate item order | 8 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.042658 | 0.590504 |
| Sequential | conditional | inappropriate use of line chart | 9 | 1 | 1.000000 | 0.111111 | 0.200000 | 0.241095 | 0.713955 |
| Sequential | conditional | inappropriate use of pie chart | 31 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.128818 | 0.648243 |
| Sequential | conditional | inconsistent binning size | 14 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.047383 | 0.532585 |
| Sequential | conditional | inconsistent tick intervals | 25 | 2 | 0.000000 | 0.000000 | 0.000000 | 0.170951 | 0.732375 |
| Sequential | conditional | inverted axis | 6 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.037638 | 0.734513 |
| Sequential | conditional | misrepresentation | 158 | 187 | 0.561497 | 0.664557 | 0.608696 | 0.619807 | 0.679043 |
| Sequential | conditional | truncated axis | 43 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.173436 | 0.527491 |
| Sequential | pipeline | 3d | 71 | 16 | 0.312500 | 0.070423 | 0.114943 | 0.263534 | 0.682097 |
| Sequential | pipeline | discretized continuous variable | 10 | 1 | 0.000000 | 0.000000 | 0.000000 | 0.032393 | 0.550204 |
| Sequential | pipeline | dual axis | 15 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.063017 | 0.562337 |
| Sequential | pipeline | inappropriate axis range | 5 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.024153 | 0.446465 |
| Sequential | pipeline | inappropriate item order | 8 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.044281 | 0.723831 |
| Sequential | pipeline | inappropriate use of line chart | 9 | 2 | 0.500000 | 0.111111 | 0.181818 | 0.150680 | 0.418420 |
| Sequential | pipeline | inappropriate use of pie chart | 31 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.101677 | 0.689594 |
| Sequential | pipeline | inconsistent binning size | 14 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.038775 | 0.571723 |
| Sequential | pipeline | inconsistent tick intervals | 25 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.095797 | 0.586105 |
| Sequential | pipeline | inverted axis | 6 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.066394 | 0.881242 |
| Sequential | pipeline | misrepresentation | 158 | 211 | 0.497630 | 0.664557 | 0.569106 | 0.556132 | 0.748723 |
| Sequential | pipeline | truncated axis | 43 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.135096 | 0.526996 |
| Real Only | conditional | 3d | 71 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.329332 | 0.668706 |
| Real Only | conditional | discretized continuous variable | 10 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.174830 | 0.772537 |
| Real Only | conditional | dual axis | 15 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.166014 | 0.818990 |
| Real Only | conditional | inappropriate axis range | 5 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.036625 | 0.737059 |
| Real Only | conditional | inappropriate item order | 8 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.030331 | 0.598665 |
| Real Only | conditional | inappropriate use of line chart | 9 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.151654 | 0.911706 |
| Real Only | conditional | inappropriate use of pie chart | 31 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.136757 | 0.628724 |
| Real Only | conditional | inconsistent binning size | 14 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.085353 | 0.677600 |
| Real Only | conditional | inconsistent tick intervals | 25 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.181844 | 0.732000 |
| Real Only | conditional | inverted axis | 6 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.028803 | 0.609145 |
| Real Only | conditional | misrepresentation | 158 | 208 | 0.586538 | 0.772152 | 0.666667 | 0.635556 | 0.703107 |
| Real Only | conditional | truncated axis | 43 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.156143 | 0.614816 |
| Real Only | pipeline | 3d | 71 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.285275 | 0.733806 |
| Real Only | pipeline | discretized continuous variable | 10 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.068459 | 0.622143 |
| Real Only | pipeline | dual axis | 15 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.064116 | 0.561375 |
| Real Only | pipeline | inappropriate axis range | 5 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.040674 | 0.831919 |
| Real Only | pipeline | inappropriate item order | 8 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.021702 | 0.573171 |
| Real Only | pipeline | inappropriate use of line chart | 9 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.040089 | 0.413216 |
| Real Only | pipeline | inappropriate use of pie chart | 31 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.113739 | 0.696196 |
| Real Only | pipeline | inconsistent binning size | 14 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.057512 | 0.602146 |
| Real Only | pipeline | inconsistent tick intervals | 25 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.090522 | 0.544295 |
| Real Only | pipeline | inverted axis | 6 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.014432 | 0.492240 |
| Real Only | pipeline | misrepresentation | 158 | 227 | 0.537445 | 0.772152 | 0.633766 | 0.585974 | 0.783579 |
| Real Only | pipeline | truncated axis | 43 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.103876 | 0.585441 |

## Appendix B. Reproducibility

- Random seed: 42.
- Fixed classification threshold: 0.5.
- Official selected real-only epoch: 27.
- Real manifest SHA-256:
  4c6dd7d8dce2a7cf060175e54620ea9112c36aaa377ecb24408ec766bb21226e
- Held-out ordered IDs SHA-256:
  36c4a7823924d69e137f9032dbf51f82d36f104c66c6baa341dd195ba71b1301
- Held-out targets SHA-256:
  337e499f8e58a25b8d2ac1739c9f6c844a3fc6a4ae1b15688e71f0234a8f0ea4
- Preprocessed held-out images SHA-256:
  aad11c9cdbe2c7a0586a137937f02b45bb79b14c6cdf9be293b7367241976405
- Sequential prediction cache SHA-256:
  a16a3edc384e6e2b8a3725df6f041692e342e37af264a3d2ffff5205d114168b
- Real-only prediction cache SHA-256:
  9f1c74454c8234d5b8e09173c80af216b0022abed90161df09dedffe62e5205e
- Real-only frozen protocol SHA-256:
  c28e3588c8bb7c874ae812838179ea323cd430041db21a7aeba6201881de5c60
- Real-only selected model weights SHA-256:
  bd4614e1086b11c61a1ce1254a61c4053053f431fc18192fe9c92e71cd837483

All comparative metrics were calculated from
the frozen official prediction caches.

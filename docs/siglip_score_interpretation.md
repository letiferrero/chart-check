# SigLIP score precision, conditional categories and multiple warnings

## Findings

The deployed branch described by PR #13 rounds API category scores to four decimal
places and renders binary/category scores with `toFixed(2)`. For example,
0.9996676445 becomes 1.00 on the page. A stored 3D score of 0.9999989271 also
becomes exactly 1.0 at the API boundary after rounding to four decimals.

This is not only formatting: mathematically the sigmoid of a finite logit is
strictly between 0 and 1, but finite precision can return exact endpoints. In a
local PyTorch check, float32 sigmoid(17) returned 1.0; float64 returned
0.9999999586006244. Saturation is possible and a high sigmoid output is not
validated confidence or evidence that the deployment is broken.

The already-saved 500-image predictions for this checkpoint show 20
misrepresentation scores >=0.995 (displayed as 1.00 at two decimals), and 36 3D
scores >=0.995, including 15 >=0.99995. These are descriptive checks of existing
outputs, not threshold tuning or a new model evaluation. Different models can
have different logit magnitudes and calibration; their score scales need not
match despite using the same sigmoid function.

## Why a negative chart can have high raw category scores

`sequential.py::loss_fn` computes binary BCE on all training images, but category
BCE only where the ground-truth binary label is positive. Consequently, SigLIP's
12 outputs are conditional category-head responses intended for misleading
charts. They were not trained to become zero on non-misleading inputs, and the
heads have no architectural constraint tying them together.

Among the 158 negative binary decisions in the saved test predictions, 148 have
at least one raw category score >=0.5. The serving code already suppresses their
warnings and top categories; the frontend nevertheless displayed all raw scores
as ordinary prediction results, which was misleading presentation.

A positive binary output also does not guarantee any category score >=0.5. The
UI must acknowledge that case instead of forcing an unsupported label. Making
the neural heads intrinsically consistent would be a different training/model
experiment; this correction does not change model weights, threshold or results.

## Correction

- API: return original numeric scores without four-decimal rounding. Threshold
  decisions continue to use original values. SigLIP responses explicitly declare
  `category_score_type: conditional_on_misleading`.
- Frontend: show >0.999 / <0.001 at the extremes, three decimals otherwise, and
  the unrounded API value in the score tooltip. A value just below 0.5 is shown
  as <0.500 instead of rounding across the warning boundary. No scores are
  clipped, rescaled or converted into artificial zero/one predictions.
- Negative binary: show no category assignments or ordinary category-score panel.
  Preserve raw outputs only inside a closed **Raw category scores — not applied**
  section with an explanation. This also defensively suppresses any legacy
  ungated category warnings on the frontend.
- Positive binary: list ALL above-threshold warnings, not only the highest one.
  The summary names the first and all additional potential categories, each
  with its score. For example: **Potential issue: Misrepresentation (0.972).
  Also possible: Truncated axis (0.610).** The binary score itself is not shown:
  the title carries it: "Likely misleading" when a category reached 0.5,
  "Potentially misleading" when the binary decision is positive but no category
  did, "Not flagged as misleading" otherwise.
- Ranked top-two suggestions appear separately only when no category reaches its
  threshold. They are explicitly labelled below-threshold, unassigned suggestions.
- Legacy models without binary outputs retain their independent category display.

This preserves offline evaluation semantics. Do not silently multiply binary and
category scores or force categories to zero in `issue_scores`: that would change
the meaning of stored outputs and could invalidate thresholds or comparisons.
The category head itself remains experimental and uncalibrated.

## Validation and rollout

52 API tests passed, with one pre-existing missing Keras fixture skipped. Six
frontend regression checks passed: extreme values, conditional metadata, negative
binary with high category scores, multiple issues, positive binary with no
category above threshold, and legacy models. Local browser fixtures confirmed
both the two-issue summary/cards and negative decision with the raw panel closed;
expanding it showed the explanatory text and retained the original raw scores.

This change is based on Jacopo's deployed branch from PR #13. Deploy the backend
and frontend corrections together. It does not merge or replace the separate
image-quality-warning PR. No live service was redeployed during this work.

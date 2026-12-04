# Advisory image-quality warning

## Visitor flow

1. Select an original PNG/JPEG and preview it.
2. The browser checks pixel dimensions and a conservative blur heuristic locally.
3. When Analyze is pressed for a flagged image, show **This image may be difficult
   to read**, the reasons, and **Choose another image / Continue anyway / Go back**.
4. No prediction request is sent until Continue anyway is chosen. Continue sends
   the original File, unchanged, through the existing prediction pipeline.
5. Keep the warning beside the chart through loading and results. Confirmation
   applies only to the selected file; replacing/removing it clears confirmation.

No super-resolution, sharpening, OCR correction, cropping or upload re-encoding
is applied. The small in-memory canvas is used only to measure image quality.
Invalid/corrupt files remain subject to the existing client/API validation.

## Implementation and limitations

This change is frontend-only and works with every model. There is no additional
API endpoint, upload or dependency, and no model score is used as a quality score.
It is an advisory usability check, not an assurance of text readability or a
server-side access control.

Initial, **provisional** thresholds are centralized in `public/js/quality.js`:
long side <480 pixels or short side <160 pixels triggers a resolution advisory.
Blur is estimated on a white-composited grayscale sample (maximum side 1024,
never upscaled), using Laplacian energy divided by central-gradient energy.
A ratio <0.12 triggers a blur advisory only when gradient energy averages >=2
and at least 1% of sampled pixels have gradient energy >16. These support checks
avoid interpreting a blank background alone as evidence of blur. Failure of
canvas inspection produces an explicit quality-check-unavailable advisory that
can still be overridden.

These thresholds have **not** been validated for sensitivity/specificity on real
charts. Synthetic clear/blurred fixtures verify behavior, not real-world accuracy.
Large images can still contain illegible text; smooth chart elements can resemble
blur, and a high-resolution upscaled image may escape the check. A non-flagged
image must never be labelled "readable", "high quality", or "reliable".

Before treating the detector as validated, use validation images and controlled
blur/downscaling to measure false alarms/missed issues and adjust the policy.
Do not tune it on the final held-out test images or promise a measured effect on
prediction accuracy. Until then use the cautious "may be difficult to read"
wording and keep this as a soft, optional warning.

## Jacopo's integration

Merge/deploy the frontend assets together: `quality.js`, `app.js`, `index.html`,
and `styles.css`. `quality.js` must load before `app.js`. This change is independent
of the SigLIP backend PR and changes neither the API contract nor the model
selection. After deployment verify a tiny chart prompts before any `/api/predict`
request, Continue uploads once, Go back uploads nothing, choosing a new flagged
image asks again, and the notice remains visible beside the results.

Checks: `node --test frontend/tests/quality.test.cjs` and `node --check` on the two
changed JavaScript files. The flow checks cover original File identity, no upload
before confirmation, retaining the notice, replacement/reset, and back navigation.

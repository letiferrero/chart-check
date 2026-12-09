# Image clarity check

## Visitor flow

Every upload goes through three steps, one after the other:

1. **Is the image clear?** The browser checks the pixel size and a conservative
   blur heuristic locally. A too small or blurred image stops here: the panel
   **This image is not clear enough to analyze** lists the reasons (for a small
   image, its size and the minimum: 320 pixels on the longer side, 160 on the
   shorter side) and offers only **Check another chart**. Nothing is uploaded.
2. **Is it a chart?** Only a clear image is sent to `/check-chart`. An image the
   chart detector rejects shows "This doesn't look like a chart" and, again,
   only **Check another chart**.
3. **Analysis.** A clear chart shows **Ready to analyze**; the Analyze button
   sends the original File, unchanged, to `/predict`.

No super-resolution, sharpening, OCR correction, cropping or upload re-encoding
is applied. The small in-memory canvas is used only to measure image quality.
Invalid/corrupt files remain subject to the existing client/API validation.

## Implementation and limitations

The clarity check is frontend-only and works with every model. It adds no API
endpoint, upload or dependency, and no model score is used as a quality score.
It is not an assurance of text readability, nor a server-side access control:
the API does not repeat it.

Initial, **provisional** thresholds are centralized in `public/js/quality.js`:
long side <320 pixels or short side <160 pixels triggers a resolution advisory.
The long side was lowered from 480 to 320 on 2026-12-08: the models shrink every
image to 384 (SigLIP) or 224 pixels (CNN, EfficientNet), and readable charts of
about 330-475 pixels were refused. 320 still exceeds the CNN and EfficientNet
input. On the 500 test charts, 20 have a long side between 320 and 480 and SigLIP
gets 19 right (the other two models 20), but all 20 are misleading, so small clean
charts are untested.
Blur is estimated on a white-composited grayscale sample (maximum side 1024,
never upscaled), using Laplacian energy divided by central-gradient energy.
A ratio <0.12 triggers a blur advisory only when gradient energy averages >=2
and at least 1% of sampled pixels have gradient energy >16. These support checks
avoid interpreting a blank background alone as evidence of blur. Failure of
canvas inspection leaves blur unknown: only the resolution is checked then.

These thresholds have **not** been validated for sensitivity/specificity on real
charts. Synthetic clear/blurred fixtures verify behavior, not real-world accuracy.
Large images can still contain illegible text; smooth chart elements can resemble
blur, and a high-resolution upscaled image may escape the check. A non-flagged
image must never be labelled "readable", "high quality", or "reliable".

Before treating the detector as validated, use validation images and controlled
blur/downscaling to measure false alarms/missed issues and adjust the policy.
Do not tune it on the final held-out test images or promise a measured effect on
prediction accuracy. Because a flagged image can no longer be
analyzed, a false alarm now blocks a usable chart: watch for reports of this.

## Integration

`quality.js` must load before `app.js` (`app.js` reads `QUALITY_POLICY`). After
deployment verify that a tiny or blurred chart stops at "not clear enough" with
no `/api/check-chart` or `/api/predict` request, that a clear non-chart stops at
"This doesn't look like a chart", and that a clear chart reaches Ready to analyze.

Checks: `node --test frontend/tests/quality.test.cjs` and `node --check` on
`quality.js` and `app.js`. The flow tests cover the order of the steps, no upload
for an unclear image, the original File sent for analysis, and an image removed
while the chart check runs.

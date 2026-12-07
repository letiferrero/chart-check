
# Chart Check — Prediction API Contract

Version: 0.1
Status: Draft
Owner: Diogo Borges

## 1. Purpose

The Prediction API connects the Chart Check website
to the selected machine learning model.

It receives a chart image and returns potential
visual design issues, issue scores, selected
warnings and short explanations.

The API does not perform factual verification
or precise issue localization.

## 2. Endpoint

- Method: POST
- Endpoint: /predict
- Request format: multipart/form-data
- Response format: application/json

## 3. Input

- Field name: file
- Accepted formats: PNG, JPEG
- Accepted MIME types: image/png, image/jpeg
- Maximum file size: 10 MB (10,000,000 bytes)
- One image per request

The backend must validate the file format,
file size and image integrity.

## 4. Response

The response contains:

- model_version: string identifying the model.
- is_mock: boolean indicating simulated results.
- issue_scores: ordered list of 12 issue scores.
- warnings: list of selected potential issues.
- disclaimer: limitations of the analysis.

Each issue score contains:

- category: string
- score: number between 0 and 1

Each warning contains:

- category: string
- score: number between 0 and 1
- explanation: short human-readable description

When the chart gate is on (`CHART_GATE_PATH`, see `docs/gate.md`), every
response also contains:

- is_chart: boolean, whether the upload looks like a chart.
- chart_score: number between 0 and 1 (a ranking score, not a probability).
- gate_version: string identifying the gate.

When is_chart is false, nothing was classified: issue_scores and warnings
are empty, there is no binary_score, is_misleading or top_categories, and
message holds the text to show ("This doesn't look like a chart...").

## 5. Target Labels

The API uses the original Misviz category names
in the following fixed order:

0. 3d
1. discretized continuous variable
2. dual axis
3. inappropriate axis range
4. inappropriate item order
5. inappropriate use of line chart
6. inappropriate use of pie chart
7. inconsistent binning size
8. inconsistent tick intervals
9. inverted axis
10. misrepresentation
11. truncated axis

The task is multi-label classification.
Multiple issues may be detected in one image.

Scores are independent and do not need to sum to 1.

## 6. Warning Selection

The initial mock threshold is 0.5.

Issues with scores greater than or equal to
the threshold are included in the warnings list.

Warnings are sorted by descending score.

Final thresholds will be determined separately
for each category using validation data.

If no issue reaches its threshold, the API
returns an empty warnings list.

An empty warnings list does not guarantee
that the chart is accurate or free of issues.

Model scores should not be interpreted as
calibrated probabilities unless validated.

## 7. Category Explanations

- 3d: 3D perspective may distort visual proportions.
- discretized continuous variable: Grouping continuous
  values may hide meaningful differences.
- dual axis: Different axis scales may suggest
  misleading relationships.
- inappropriate axis range: The selected axis range
  may distort the interpretation of values.
- inappropriate item order: The ordering of items
  may influence interpretation.
- inappropriate use of line chart: A line chart
  may imply an unsupported continuous relationship.
- inappropriate use of pie chart: A pie chart
  may be unsuitable for the represented data.
- inconsistent binning size: Unequal bin widths
  may distort comparisons.
- inconsistent tick intervals: Irregular tick
  intervals may distort perceived differences.
- inverted axis: A reversed axis may lead to
  misleading interpretations.
- misrepresentation: Visual elements may not
  accurately represent the displayed values.
- truncated axis: A truncated axis may exaggerate
  differences between values.

## 8. Error Handling

| HTTP Status | Description |
|-------------|-------------|
| 200 | Successful prediction |
| 400 | Invalid or corrupted image |
| 413 | File exceeds maximum size |
| 415 | Unsupported image format |
| 422 | Missing required file |
| 500 | Internal prediction error |
| 503 | Model temporarily unavailable |

Example error response:

{
  "detail": "Unsupported image format. Please upload a PNG or JPEG image."
}

## 9. Frontend Behaviour

Before prediction:
- Allow the user to upload a PNG or JPEG image.
- Display an image preview.
- Validate the file format and size.

During prediction:
- Display "Analyzing your chart...".
- Disable the prediction button.
- Prevent duplicate requests.

After prediction:
- When is_chart is false, display the message instead of any score.
- Display the issue scores and selected warnings.
- Display short category explanations.
- Display the disclaimer.
- Clearly identify mock results when is_mock is true.

On error:
- Display a clear error message.
- Re-enable the prediction button.
- Allow the user to retry.

## 10. Mock Response

The example response is available in:

docs/mock_response.json

All mock scores are simulated and do not
represent actual model predictions.

The mock response allows frontend development
before the machine learning models are trained.

## 11. Model Integration

The API response structure must remain consistent
regardless of the selected model architecture.

Model outputs must be mapped to the agreed
category names and order.

The handling of categories not supported by
a selected model must be agreed before integration.

Unsupported categories must not be assigned
fabricated prediction scores.

## 12. Future Improvements

- Category-specific decision thresholds.
- Model version tracking.
- Prediction latency monitoring.
- Deployment and integration testing.
- Model performance monitoring.

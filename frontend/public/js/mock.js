// MOCK DATA: invented results, not produced by a model and not based on the upload.
// They follow the Prediction API contract, version 0.1.

// The example response that comes with the contract.
const CONTRACT_MOCK = {
  model_version: "mock-v0.1",
  is_mock: true,
  issue_scores: [
    { category: "3d", score: 0.08 },
    { category: "discretized continuous variable", score: 0.12 },
    { category: "dual axis", score: 0.05 },
    { category: "inappropriate axis range", score: 0.24 },
    { category: "inappropriate item order", score: 0.10 },
    { category: "inappropriate use of line chart", score: 0.03 },
    { category: "inappropriate use of pie chart", score: 0.07 },
    { category: "inconsistent binning size", score: 0.04 },
    { category: "inconsistent tick intervals", score: 0.15 },
    { category: "inverted axis", score: 0.06 },
    { category: "misrepresentation", score: 0.78 },
    { category: "truncated axis", score: 0.94 },
  ],
  warnings: [
    {
      category: "truncated axis",
      score: 0.94,
      explanation: "The axis may exaggerate differences between values.",
    },
    {
      category: "misrepresentation",
      score: 0.78,
      explanation: "Visual elements may not accurately represent the displayed values.",
    },
  ],
  disclaimer:
    "Mock response with simulated scores. Design warnings do not constitute factual verification or precise issue localization.",
};

// The same response with no warnings: every score is below 0.5.
const NO_WARNINGS_MOCK = {
  ...CONTRACT_MOCK,
  issue_scores: CONTRACT_MOCK.issue_scores.map(({ category, score }) => ({
    category,
    score: score < 0.5 ? score : 0.11,
  })),
  warnings: [],
};

// A SigLIP-style response: binary decision plus the two top-ranked categories.
const BINARY_MOCK = {
  ...CONTRACT_MOCK,
  category_score_type: "conditional_on_misleading",
  binary_score: 0.91,
  is_misleading: true,
  top_categories: [CONTRACT_MOCK.issue_scores[11], CONTRACT_MOCK.issue_scores[10]],
};

// Negative binary decision: no warnings and no top categories, whatever the scores.
const BINARY_NEGATIVE_MOCK = {
  ...CONTRACT_MOCK,
  category_score_type: "conditional_on_misleading",
  binary_score: 0.12,
  is_misleading: false,
  top_categories: [],
  warnings: [],
};

const MOCK_REPLIES = {
  warnings: { status: 200, body: CONTRACT_MOCK },
  binary: { status: 200, body: BINARY_MOCK },
  binaryNegative: { status: 200, body: BINARY_NEGATIVE_MOCK },
  none: { status: 200, body: NO_WARNINGS_MOCK },
  malformed: { status: 200, body: { unexpected: "this is not a valid response" } },
  invalid: { status: 400, body: { detail: "Invalid or corrupted image." } },
  large: { status: 413, body: { detail: "File exceeds maximum size." } },
  format: { status: 415, body: { detail: "Unsupported image format. Please upload a PNG or JPEG image." } },
  // FastAPI sends a list for this error.
  missing: { status: 422, body: { detail: [{ type: "missing", loc: ["body", "file"], msg: "Field required", input: null }] } },
  server: { status: 500, body: { detail: "Internal prediction error" } },
  unavailable: { status: 503, body: { detail: "Model temporarily unavailable" } },
};

// Imitates an API call: waits a moment, then answers with the chosen scenario.
function mockRequest(scenario, signal) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      if (scenario === "offline") reject(new TypeError("Mock network failure"));
      else if (scenario === "timeout") reject(new DOMException("Mock timeout", "TimeoutError"));
      else resolve(MOCK_REPLIES[scenario]);
    }, 1500);

    signal.addEventListener("abort", () => {
      clearTimeout(timer);
      reject(signal.reason);
    });
  });
}

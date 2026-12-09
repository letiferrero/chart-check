// Settings for the website. This is the first file to open when connecting the API.
// NEVER put a secret key here: everything in this folder is visible to visitors.
// The key goes in frontend/.env (see frontend/README.md).

const CONFIG = {
  // true  = use the sample responses in mock.js
  // false = send the chart to the real API
  USE_MOCK: false,

  // Our own small server (frontend/server.py) receives this call, adds the secret
  // key, and passes the chart on to POST /predict of the model API.
  API_URL: "/api/predict",

  // The models that can be chosen on the page (GET /models of the model API).
  MODELS_URL: "/api/models",

  // The names visitors see for the models of GET /models, in the order of the
  // model buttons. "id" is the name the API uses (the model's folder or file in
  // the bucket); "short" and "kind" are the two lines of its button. A model not
  // listed here appears after these, under its id.
  MODEL_NAMES: [
    { id: "cnn_from_scratch_real_only", name: "Basic model (CNN)", short: "CNN", kind: "Basic" },
    { id: "efficientnet_b0_sequential_10k_real", name: "Vision model (EfficientNet)", short: "EfficientNet", kind: "Vision" },
    { id: "siglip_sequential_10k_real_binary", name: "Vision-language model (SigLIP)", short: "SigLIP", kind: "Vision-language" },
  ],

  // Says whether an uploaded image looks like a chart (POST /check-chart).
  CHECK_CHART_URL: "/api/check-chart",

  // From the API contract.
  FILE_FIELD_NAME: "file",
  MAX_FILE_BYTES: 10000000,

  // Stop waiting for the API after this long (milliseconds).
  TIMEOUT_MS: 60000,
};

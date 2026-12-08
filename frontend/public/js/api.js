// Everything that talks to the API (Prediction API contract, version 0.1).

// An error with a message that can be shown to visitors.
class AnalysisError extends Error {
  constructor(title, message, { fileProblem = false, details = [] } = {}) {
    super(message);
    this.title = title;
    this.fileProblem = fileProblem;   // true when another file is the likely solution
    this.details = details;           // extra lines sent by the API
  }
}

// ---------- Reading a successful response ----------

// Checks the response and prepares it for the page.
function parseResponse(body) {
  // The chart gate (when the API has one) may answer that the upload is not a chart.
  if (body && body.is_chart === false) return parseNotChart(body);

  const looksRight =
    body &&
    typeof body.model_version === "string" &&
    typeof body.is_mock === "boolean" &&
    typeof body.disclaimer === "string" &&
    Array.isArray(body.issue_scores) &&
    Array.isArray(body.warnings) &&
    body.issue_scores.length > 0;
  if (!looksRight) throw unreadableResponse();

  return {
    modelVersion: body.model_version,
    isMock: body.is_mock,
    scores: body.issue_scores.map(parseScore),
    warnings: body.warnings.map(parseWarning),   // the API already chose and sorted them
    disclaimer: body.disclaimer,
    conditionalCategories: body.category_score_type === "conditional_on_misleading",
    axisCheck: parseAxisCheck(body.axis_check),
    ...parseBinary(body),
  };
}

// "This doesn't look like a chart": no scores at all, only the gate's score and message.
function parseNotChart(body) {
  const score = body.chart_score;
  const looksRight =
    typeof body.model_version === "string" &&
    typeof body.is_mock === "boolean" &&
    typeof body.disclaimer === "string" &&
    Number.isFinite(score) && score >= 0 && score <= 1;
  if (!looksRight) throw unreadableResponse();
  return {
    notChart: true,
    modelVersion: body.model_version,
    isMock: body.is_mock,
    chartScore: score,
    message: typeof body.message === "string" ? body.message : "This doesn't look like a chart.",
    disclaimer: body.disclaimer,
  };
}

// Models with a separate binary head (SigLIP) also say whether the chart as a
// whole looks misleading. Older models leave these fields out: then null / [].
function parseBinary(body) {
  if (body.is_misleading === undefined || body.is_misleading === null) {
    return { isMisleading: null, binaryScore: null, topCategories: [] };
  }
  const score = body.binary_score;
  const looksRight =
    typeof body.is_misleading === "boolean" &&
    Number.isFinite(score) && score >= 0 && score <= 1 &&
    (body.top_categories === undefined || Array.isArray(body.top_categories));
  if (!looksRight) throw unreadableResponse();
  return {
    isMisleading: body.is_misleading,
    binaryScore: score,
    topCategories: (body.top_categories || []).map(parseScore),
  };
}

function parseScore(item) {
  const category = item && findCategory(item.category);
  const isValid = category && Number.isFinite(item.score) && item.score >= 0 && item.score <= 1;
  if (!isValid) throw unreadableResponse();
  return { category, score: item.score };
}

function parseWarning(item) {
  const { category, score } = parseScore(item);
  if (typeof item.explanation !== "string") throw unreadableResponse();
  return { category, score, explanation: item.explanation };
}

// ---------- Errors ----------

function unreadableResponse() {
  return new AnalysisError(
    "The results could not be read",
    "The analysis service sent a response this page does not understand. Try again in a moment."
  );
}

// "detail" is a text for most errors and a list for FastAPI's 422.
// Returns a list of lines in both cases.
function readDetails(body) {
  const detail = body && body.detail;
  if (typeof detail === "string") return [detail];
  if (!Array.isArray(detail)) return [];

  return detail
    .filter((item) => item && typeof item.msg === "string")
    .map((item) => {
      const field = Array.isArray(item.loc) ? item.loc.filter((part) => part !== "body").join(" > ") : "";
      return field ? `${field}: ${item.msg}` : item.msg;
    });
}

function errorFromStatus(status, body) {
  const details = readDetails(body);

  switch (status) {
    case 400:
      return new AnalysisError("The image could not be used", "It may be invalid or damaged. Choose a different PNG or JPEG.", { fileProblem: true, details });
    case 413:
      return new AnalysisError("The file is too large", "Choose a smaller image.", { fileProblem: true, details });
    case 415:
      return new AnalysisError("This image format is not supported", "Choose a PNG or JPEG image.", { fileProblem: true, details });
    case 422:
      return new AnalysisError("The request was not complete", "The analysis service did not receive everything it needs. Try again, or choose the file again.", { details });
    case 401:
    case 403:
      return new AnalysisError("Access was refused", "This website is not authorized to use the analysis service. Please tell the project team.");
    case 429:
      return new AnalysisError("The service is busy", "Too many charts are being analyzed right now. Wait a minute and try again.");
    case 503:
      return new AnalysisError("The model is temporarily unavailable", "Wait a moment and try again. Your chart is still here.");
    case 504:
      return new AnalysisError("The analysis took too long", "The service did not answer in time. Try again.");
    case 404:
    case 405:
    case 501:
      return new AnalysisError("Analysis is not available", "The analysis service is not connected to this website yet.");
    default:
      return new AnalysisError("The analysis failed", "Something went wrong in the analysis service. Your chart is still here, so you can try again.");
  }
}

// ---------- Sending the chart ----------

// The models the API offers and its default one: { names: [...], default: name or null }.
// names is [] if the API offers none or cannot say.
async function fetchModels() {
  const none = { names: [], default: null };
  if (CONFIG.USE_MOCK) return none;
  try {
    const response = await fetch(CONFIG.MODELS_URL);
    if (!response.ok) return none;
    const body = await response.json();
    const names = Array.isArray(body.models) ? body.models.filter((name) => typeof name === "string") : [];
    return { names, default: typeof body.default === "string" ? body.default : null };
  } catch {
    return none;
  }
}

// Asks the chart detector, as soon as an image is chosen, whether it is a chart.
// Resolves to a "not a chart" result (as parseNotChart gives) when it is not,
// or to null when it is a chart or the detector cannot say (none configured,
// an error, the mock): the analysis then goes on, and POST /predict still
// refuses an image that is not a chart.
async function checkChart(file) {
  if (CONFIG.USE_MOCK) return null;
  const form = new FormData();
  form.append(CONFIG.FILE_FIELD_NAME, file, file.name);
  try {
    const response = await fetch(CONFIG.CHECK_CHART_URL, { method: "POST", body: form });
    if (!response.ok) return null;
    const body = await response.json();
    if (!body || body.is_chart !== false) return null;
    return parseNotChart({ ...body, is_mock: false, chart_score: body.score });
  } catch {
    return null;
  }
}

// Sends the original, unmodified file. model is a name from fetchModels(),
// or "" for the API's default model. skipChartCheck: the visitor chose
// "Analyze anyway" after the chart detector refused the image.
function predictUrl(model, skipChartCheck) {
  const params = new URLSearchParams();
  if (model) params.set("model", model);
  if (skipChartCheck) params.set("skip_chart_check", "true");
  const query = params.toString();
  return query ? `${CONFIG.API_URL}?${query}` : CONFIG.API_URL;
}

async function apiRequest(file, signal, model, skipChartCheck = false) {
  const form = new FormData();
  form.append(CONFIG.FILE_FIELD_NAME, file, file.name);

  const url = predictUrl(model, skipChartCheck);
  const response = await fetch(url, { method: "POST", body: form, signal });
  const text = await response.text();
  let body = null;   // stays null if the answer is not JSON
  try {
    body = JSON.parse(text);
  } catch {}
  return { status: response.status, body };
}

// Analyzes a chart. Rejects with an AnalysisError, or with an AbortError if the
// visitor pressed Cancel (through the given AbortController).
async function analyzeChart(file, controller, mockScenario, model = "", skipChartCheck = false) {
  const timer = setTimeout(
    () => controller.abort(new DOMException("Timed out", "TimeoutError")),
    CONFIG.TIMEOUT_MS
  );

  try {
    const { status, body } = CONFIG.USE_MOCK
      ? await mockRequest(mockScenario, controller.signal)
      : await apiRequest(file, controller.signal, model, skipChartCheck);

    if (status !== 200) throw errorFromStatus(status, body);
    return parseResponse(body);
  } catch (error) {
    if (error instanceof AnalysisError || error.name === "AbortError") throw error;
    if (error.name === "TimeoutError") throw errorFromStatus(504);
    throw new AnalysisError("The service could not be reached", "Check your internet connection and try again.");
  } finally {
    clearTimeout(timer);
  }
}

// The rule-based axis check, or null when the API did not run it.
function parseAxisCheck(check) {
  if (!check || typeof check !== "object") return null;
  if (!["truncated", "from_zero", "unknown"].includes(check.status)) return null;
  return {
    status: check.status,
    reason: typeof check.reason === "string" ? check.reason : "",
    lowestTick: Number.isFinite(check.lowest_tick) ? check.lowest_tick : null,
  };
}

// Runs the rule-based axis check on request. Resolves to { status, reason, lowestTick };
// rejects when the check is unavailable or the answer cannot be read.
async function checkAxis(file) {
  const form = new FormData();
  form.append(CONFIG.FILE_FIELD_NAME, file, file.name);
  const response = await fetch(CONFIG.AXIS_CHECK_URL, { method: "POST", body: form });
  if (!response.ok) throw new Error(`axis check: ${response.status}`);
  const parsed = parseAxisCheck(await response.json());
  if (!parsed) throw new Error("axis check: unreadable answer");
  return parsed;
}

// Runs the main page, one step after the other:
//   1. is the image clear (resolution, blur)? If not: stop, check another chart.
//   2. is it a chart (chart detector)? If not: stop, check another chart.
//   3. analyze it -> results or error.

const get = (id) => document.getElementById(id);

const fileInput = get("file-input");
const chartPane = document.querySelector(".chart-pane");

let currentFile = null;      // the original file, sent to the API unchanged
let previewUrl = null;       // temporary address used to show the preview
let activeRequest = null;    // AbortController while an analysis is running
let readyToAnalyze = false;  // true once the image passed steps 1 and 2
let forceAnalyze = false;    // the visitor chose "Analyze anyway" after a "not a chart"
let latestSelection = 0;     // lets us ignore an older file that loads late

// ---------- Showing things ----------

// Shows one panel on the right: empty, ready, loading, results or error.
function showPanel(name) {
  for (const panel of document.querySelectorAll("[data-panel]")) {
    panel.hidden = panel.dataset.panel !== name;
  }
  get("chart-actions").hidden = name === "loading";
  for (const id of ["demo-scenario", "model-select", "analyze-button", "retry-button"]) {
    get(id).disabled = name === "loading";
  }

  // Moves keyboard and screen-reader users to the new content.
  const heading = document.querySelector(`[data-panel="${name}"] h2[tabindex]`);
  if (heading) heading.focus({ preventScroll: true });

  // On small screens the panel is below the chart, so bring it into view.
  const isSmallScreen = window.matchMedia("(max-width: 800px)").matches;
  if (isSmallScreen && name !== "empty" && name !== "ready") {
    get("panel").scrollIntoView({ block: "start" });
  }
}

function showFileError(message) {
  const box = get("file-error");
  box.textContent = message;
  box.hidden = !message;
  if (message) box.scrollIntoView({ block: "nearest" });
}

function formatSize(bytes) {
  if (bytes < 1000) return `${bytes} B`;
  if (bytes < 1000000) return `${Math.round(bytes / 1000)} KB`;
  return `${Number((bytes / 1000000).toFixed(1))} MB`;
}

// ---------- Choosing a file ----------

// Returns an error message, or "" if the file looks fine.
// The API must still do its own checks: these only help the visitor.
async function findFileProblem(file) {
  if (!/\.(png|jpe?g)$/i.test(file.name)) return "This file type is not supported. Choose a PNG or JPEG image.";
  if (file.size === 0) return "This file is empty. Choose another image.";
  if (file.size > CONFIG.MAX_FILE_BYTES) {
    return `This file is larger than the ${formatSize(CONFIG.MAX_FILE_BYTES)} limit. Choose a smaller image.`;
  }

  // The first bytes show what the file really is, whatever its name says.
  try {
    const bytes = new Uint8Array(await file.slice(0, 8).arrayBuffer());
    const startsWith = (signature) => signature.every((value, index) => bytes[index] === value);
    const isPng = startsWith([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    const isJpeg = startsWith([0xff, 0xd8, 0xff]);
    if (!isPng && !isJpeg) return "This file is not a real PNG or JPEG image. Choose another one.";
  } catch {
    return "This file could not be read. Choose it again or try another one.";
  }
  return "";
}

async function selectFiles(files) {
  if (activeRequest || files.length === 0) return;
  const selection = ++latestSelection;

  if (files.length > 1) {
    showFileError("Choose one chart at a time.");
    return;
  }

  const file = files[0];
  const problem = await findFileProblem(file);
  if (selection !== latestSelection) return;
  if (problem) {
    showFileError(problem);
    return;
  }

  const url = URL.createObjectURL(file);
  let quality = null;
  try { quality = await inspectImageQuality(url); } catch {}
  if (selection !== latestSelection || !quality) {
    URL.revokeObjectURL(url);
    if (selection === latestSelection) {
      showFileError("This image appears to be damaged and could not be opened. Choose another one.");
    }
    return;
  }

  // The file opens: it replaces the previous chart and its results.
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  currentFile = file;
  previewUrl = url;
  readyToAnalyze = false;
  forceAnalyze = false;
  showFileError("");
  get("preview-image").src = url;
  get("file-name").textContent = file.name;
  get("file-size").textContent = formatSize(file.size);
  get("dropzone").hidden = true;
  get("preview").hidden = false;

  // Step 1: a blurred or too small image goes no further.
  if (!quality.isClear) {
    get("quality-reasons").replaceChildren(...quality.issues.map((reason) => {
      const item = document.createElement("li");
      item.textContent = reason;
      return item;
    }));
    showPanel("quality");
    return;
  }

  // Step 2: only a clear image is sent to the chart detector.
  showPanel("checking");
  const notChart = await checkChart(file);
  // The visitor may have chosen or removed the image meanwhile.
  if (file !== currentFile) return;
  if (notChart) {
    showNotChart(notChart);
    return;
  }

  // Step 3 waits for the Analyze button, so a model can be chosen first.
  readyToAnalyze = true;
  showPanel("ready");
}

function reset() {
  latestSelection++;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  currentFile = null;
  readyToAnalyze = false;
  forceAnalyze = false;
  get("quality-reasons").replaceChildren();
  previewUrl = null;
  get("preview-image").removeAttribute("src");
  get("preview").hidden = true;
  get("dropzone").hidden = false;
  showFileError("");
  showPanel("empty");
  get("choose-button").focus();
}

// The name visitors see for a model of the API (CONFIG.MODEL_NAMES), else its id.
function modelName(id) {
  return CONFIG.MODEL_NAMES?.find((item) => item.id === id)?.name ?? id;
}

// The models of the API in the order of CONFIG.MODEL_NAMES; others after them.
function orderModels(ids) {
  const rank = (id) => {
    const index = (CONFIG.MODEL_NAMES ?? []).findIndex((item) => item.id === id);
    return index === -1 ? Infinity : index;
  };
  return [...ids].sort((a, b) => rank(a) - rank(b));
}

// ---------- Analyzing ----------

async function analyze() {
  // Only an image that passed the clarity and chart checks is analyzed.
  if (!currentFile || activeRequest || !readyToAnalyze) return;

  latestSelection++;   // drop any file still being checked
  activeRequest = new AbortController();
  showFileError("");
  showPanel("loading");

  try {
    const result = await analyzeChart(
      currentFile, activeRequest, get("demo-scenario").value, get("model-select").value, forceAnalyze
    );
    if (result.notChart) {
      readyToAnalyze = false;  // no other model can analyze it either
      showNotChart(result);
    } else {
      showResults(result);
    }
  } catch (error) {
    if (error.name === "AbortError") showPanel("ready");
    else showAnalysisError(error);
  } finally {
    activeRequest = null;
  }
}

function showResults({ modelVersion, isMock, scores, warnings, disclaimer, isMisleading, topCategories, conditionalCategories = false, axisCheck = null }) {
  // Conditional categories (SigLIP) only apply to a misleading chart: defend
  // the presentation even if an older API includes ungated warnings.
  // Independent heads (EfficientNet) keep their own warnings: both outputs are
  // shown side by side, even when they disagree.
  if (isMisleading === false && conditionalCategories) warnings = [];
  const count = warnings.length;
  const flagged = warnings.map((warning) => warning.category);

  showScoreSections(true);
  get("force-button").hidden = true;
  get("forced-note").hidden = !forceAnalyze;
  get("sample-tag").hidden = !isMock;
  showTopCategories(isMisleading, count === 0 ? topCategories : []);
  const inactive = isMisleading === false && conditionalCategories;
  get("category-scores-panel").hidden = inactive;
  get("inactive-category-scores").hidden = !inactive;
  get("inactive-category-scores").open = false;
  get("inactive-score-list").replaceChildren(
    ...(inactive ? scores.map((item) => createScoreRow(item, false)) : [])
  );
  get("category-score-explanation").textContent = conditionalCategories
    ? "Category scores describe possible issues assuming a misleading chart. They are estimates, not certainties, and do not override the overall decision. Multiple categories can be flagged."
    : "Each category score is independent. Multiple categories can be flagged; scores do not add up to 1 and are estimates, not certainties.";
  get("inactive-score-explanation").textContent = conditionalCategories
    ? "No category has been assigned. This category head was trained only on misleading images, so its raw scores may be high even when the binary head is negative. These values are not applied to this result."
    : "No category has been assigned. These raw head scores do not override the model's negative overall decision and are not applied to this result.";
  get("issues").replaceChildren(...warnings.map(createWarning));
  // The rule-based axis check runs only when the visitor asks ("Read the axis").
  get("axis-offer").hidden = isMock;
  get("axis-button").disabled = false;
  get("axis-button").textContent = "Read the axis (OCR)";
  if (axisCheck) showAxisCheck(axisCheck);
  else get("axis-check").hidden = true;
  get("all-scores").replaceChildren(
    ...scores.map((item) => createScoreRow(item, flagged.includes(item.category)))
  );
  get("api-disclaimer").textContent = disclaimer;
  get("model-version").textContent = modelName(modelVersion);
  get("model-version").title = modelVersion;

  if (isMisleading !== null) {
    // The binary decision comes from its own head: never infer it from the warnings.
    // "Likely" only when a category reached 0.5; a positive binary decision
    // alone, with no category above the threshold, is "Potentially".
    get("results-title").textContent = !isMisleading
      ? "Not flagged as misleading"
      : (count > 0 ? "Likely misleading" : "Potentially misleading");
    get("results-summary").textContent = isMisleading
      ? (count === 0
        ? "The model flagged the chart as a whole, but no single category reached its threshold."
        : `The model flagged the chart as a whole, with ${count === 1 ? "1 category warning" : `${count} category warnings`}.`)
      : (conditionalCategories
        ? "The model did not flag the chart, so no issue category is assigned. This does not prove that the chart is correct or free of design issues."
        : "The model did not flag the chart, and no category reached its threshold. This does not prove that the chart is correct or free of design issues.");
    if (isMisleading === false && count > 0) {
      // Only possible with independent heads: say plainly that they disagree.
      const names = warnings.map((item) => item.category.name).join(", ");
      get("results-summary").textContent =
        `The model's overall decision is not misleading, but its separate category output flagged ${count === 1 ? "1 category" : `${count} categories`}: ${names}. ` +
        "The two outputs are independent and can disagree; check these categories yourself.";
    }
    if (isMisleading && count > 0) {
      // Each flagged category with its score, e.g. "Misrepresentation (0.972)".
      const names = warnings.map((item) => `${item.category.name} (${formatModelScore(item.score)})`);
      get("results-summary").textContent = count === 1
        ? `Potential issue: ${names[0]}.`
        : `Potential issue: ${names[0]}. Also possible: ${names.slice(1).join(", ")}.`;
    }
  } else if (count === 0) {
    get("results-title").textContent = "No issues flagged";
    get("results-summary").textContent =
      `None of the ${scores.length} categories was flagged. This does not prove that the chart is correct or free of design issues.`;
  } else {
    get("results-title").textContent = count === 1 ? "1 potential issue" : `${count} potential issues`;
    get("results-summary").textContent =
      "A score shows how strongly the model responded to a category. It is not a probability.";
  }
  showPanel("results");
}

// The chart gate rejected the upload: say so, and show no scores at all.
function showNotChart({ modelVersion, isMock, chartScore, message, disclaimer }) {
  showScoreSections(false);
  // The detector can be wrong: the visitor may ask for the analysis anyway.
  get("force-button").hidden = isMock;
  get("forced-note").hidden = true;
  get("sample-tag").hidden = !isMock;
  get("results-title").textContent = "This doesn't look like a chart";
  get("results-summary").textContent = `${message} (Chart score ${chartScore.toFixed(2)}.)`;
  get("api-disclaimer").textContent = disclaimer;
  get("model-version").textContent = modelVersion;
  get("model-version").title = modelVersion;
  showPanel("results");
}

// Hides the warnings and score lists, or shows the lists again.
function showScoreSections(visible) {
  if (!visible) {
    get("top-categories").hidden = true;
    get("inactive-category-scores").hidden = true;
    get("axis-check").hidden = true;
    get("axis-offer").hidden = true;
  }
  get("issues").hidden = !visible;
  // showResults then decides again whether this panel is shown.
  get("category-scores-panel").hidden = !visible;
}

// The two top-ranked categories, for a misleading chart where no category
// reached its threshold (models with a binary decision only). The binary score
// itself is not shown: the title already says whether the chart is misleading.
function showTopCategories(isMisleading, topCategories) {
  get("top-categories").hidden = !isMisleading || topCategories.length === 0;
  if (get("top-categories").hidden) return;
  get("top-category-list").replaceChildren(
    ...topCategories.map((item) => createScoreRow(item, false))
  );
}

// The answer of the rule-based axis check, whatever it found.
const AXIS_TITLES = {
  truncated: "Axis check: the value axis may not start at zero",
  from_zero: "Axis check: the bars start at zero",
  unknown: "Axis check: the axis could not be read",
};

function showAxisCheck({ status, reason }) {
  get("axis-check").hidden = false;
  get("axis-check").dataset.status = status;
  get("axis-check-title").textContent = AXIS_TITLES[status];
  get("axis-check-reason").textContent = status === "unknown"
    ? `${reason} It works on bar charts with readable numbers on the value axis.`
    : reason;
  get("axis-check-what").hidden = status !== "truncated";
}

async function readAxis() {
  if (!currentFile) return;
  const file = currentFile;
  const button = get("axis-button");
  button.disabled = true;
  button.textContent = "Reading the axis...";
  try {
    const result = await checkAxis(file);
    if (file !== currentFile) return;
    showAxisCheck(result);
    get("axis-offer").hidden = true;
  } catch {
    if (file !== currentFile) return;
    showAxisCheck({ status: "unknown", reason: "The axis check is not available right now." });
    button.disabled = false;
    button.textContent = "Read the axis (OCR)";
  }
}

// Scores are estimates: never shown as certainty, nor with false precision.
// This formats only the text; API values and thresholds are unchanged.
function formatModelScore(score) {
  if (score > 0.99) return ">0.99";
  if (score < 0.01) return "<0.01";
  if (score >= 0.495 && score < 0.5) return "<0.50";
  return score.toFixed(2);
}

// One line in the list of all scores.
function createScoreRow({ category, score }, isFlagged) {
  const row = document.createElement("li");
  const name = document.createElement("span");
  const value = document.createElement("span");
  name.textContent = isFlagged ? `${category.name} (flagged)` : category.name;
  value.textContent = formatModelScore(score);
  value.title = `Model score: ${score}`;
  row.className = isFlagged ? "flagged" : "";
  row.append(name, value);
  return row;
}

// Builds one warning. textContent keeps API data from being read as HTML.
function createWarning({ category, score, explanation: explanationText }) {
  const item = document.createElement("li");
  const head = document.createElement("div");
  const name = document.createElement("h3");
  const scoreBox = document.createElement("div");
  const scoreValue = document.createElement("strong");
  const explanation = document.createElement("p");
  const check = document.createElement("p");
  const checkTitle = document.createElement("strong");

  head.className = "issue-head";
  name.textContent = category.name;
  scoreBox.className = "score";
  scoreValue.textContent = formatModelScore(score);
  scoreValue.title = `Model score: ${score}`;
  scoreBox.append("Model score", scoreValue);
  head.append(createDrawing(category), name, scoreBox);

  explanation.textContent = explanationText;
  check.className = "check";
  checkTitle.textContent = "What to check: ";
  check.append(checkTitle, category.check);

  item.append(head, explanation, check);
  return item;
}

function showAnalysisError(error) {
  const known = error instanceof AnalysisError;
  if (!known) console.error(error);
  const fileProblem = known && error.fileProblem;
  const details = known ? error.details : [];
  get("error-title").textContent = known ? error.title : "The analysis failed";
  get("error-message").textContent = known ? error.message : "Something unexpected went wrong. Try again.";

  get("error-details").hidden = details.length === 0;
  get("error-detail-list").replaceChildren(
    ...details.map((line) => {
      const item = document.createElement("li");
      item.textContent = line;
      return item;
    })
  );

  // Both buttons are always there: the more useful one is highlighted.
  get("retry-button").classList.toggle("primary", !fileProblem);
  get("error-replace-button").classList.toggle("primary", fileProblem);
  showPanel("error");
}

// ---------- Buttons and drag & drop ----------

for (const id of ["choose-button", "replace-button", "error-replace-button"]) {
  get(id).addEventListener("click", () => fileInput.click());
}
fileInput.addEventListener("change", () => {
  const files = [...fileInput.files];
  fileInput.value = "";   // lets the visitor choose the same file again
  selectFiles(files);
});
get("reset-button").addEventListener("click", reset);
get("another-button").addEventListener("click", reset);
get("quality-another-button").addEventListener("click", reset);
get("analyze-button").addEventListener("click", analyze);
get("axis-button").addEventListener("click", readAxis);
get("force-button").addEventListener("click", () => {
  if (!currentFile || activeRequest) return;
  forceAnalyze = true;     // kept for this file, also if another model is chosen
  readyToAnalyze = true;
  analyze();
});
get("retry-button").addEventListener("click", analyze);
get("cancel-button").addEventListener("click", () => activeRequest?.abort());

// Another model for the same chart: back to "Ready to analyze", chart kept.
get("model-select").addEventListener("change", () => {
  if (currentFile && !activeRequest && readyToAnalyze) showPanel("ready");
});

// Accept drops anywhere, so a missed drop does not leave the page.
window.addEventListener("dragover", (event) => {
  event.preventDefault();
  chartPane.classList.toggle("dragging", !activeRequest);
});
window.addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) chartPane.classList.remove("dragging");
});
window.addEventListener("drop", (event) => {
  event.preventDefault();
  chartPane.classList.remove("dragging");
  selectFiles([...event.dataTransfer.files]);
});

// ---------- First load ----------

// The model list is shown only when the API offers models to choose from.
// The API's default model is chosen at first.
fetchModels().then(({ names, default: defaultName }) => {
  if (names.length === 0) return;
  const select = get("model-select");
  select.replaceChildren(
    ...orderModels(names).map((name) => new Option(modelName(name), name, false, name === defaultName))
  );
  get("model-choice").hidden = false;
});

get("max-size").textContent = formatSize(CONFIG.MAX_FILE_BYTES);
get("min-resolution").textContent =
  `${QUALITY_POLICY.minLongSide} pixels on the longer side and ${QUALITY_POLICY.minShortSide} on the shorter side`;
get("demo-bar").hidden = !CONFIG.USE_MOCK;
for (const category of CATEGORIES) {
  const item = document.createElement("li");
  item.append(createDrawing(category), category.name);
  get("mini-list").append(item);
}

// Runs the main page: upload -> preview -> analyze -> results or error.

const get = (id) => document.getElementById(id);

const fileInput = get("file-input");
const chartPane = document.querySelector(".chart-pane");

let currentFile = null;      // the original file, sent to the API unchanged
let previewUrl = null;       // temporary address used to show the preview
let activeRequest = null;    // AbortController while an analysis is running
let currentQuality = null;
let qualityAcknowledged = false;
let currentNotChart = null;  // the "not a chart" result for the current image: no analysis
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

  // The file is fine: it replaces the previous chart and its results.
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  currentFile = file;
  currentQuality = quality;
  qualityAcknowledged = false;
  previewUrl = url;
  const qualityText = quality.needsConfirmation
    ? "Potential image-quality issue: " + quality.issues.join(" ") +
      " Predictions may be less reliable. The image will not be enhanced."
    : "";
  get("quality-notice").textContent = qualityText;
  get("quality-notice").hidden = !qualityText;
  get("quality-reasons").replaceChildren(...quality.issues.map((reason) => {
    const item = document.createElement("li");
    item.textContent = reason;
    return item;
  }));
  showFileError("");
  get("preview-image").src = url;
  get("file-name").textContent = file.name;
  get("file-size").textContent = formatSize(file.size);
  get("dropzone").hidden = true;
  get("preview").hidden = false;
  currentNotChart = null;
  showPanel("ready");
  stopIfNotChart(file);
}

// An image that is not a chart cannot be analyzed: the page says so at once
// and offers only another image.
async function stopIfNotChart(file) {
  const notChart = await checkChart(file);
  // The visitor may have chosen another image meanwhile.
  if (!notChart || file !== currentFile) return;
  currentNotChart = notChart;
  // An analysis already sent ends the same way: the API refuses the image too.
  if (!activeRequest) showNotChart(notChart);
}

function reset() {
  latestSelection++;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  currentFile = null;
  currentQuality = null;
  qualityAcknowledged = false;
  get("quality-notice").hidden = true;
  get("quality-notice").textContent = "";
  get("quality-reasons").replaceChildren();
  previewUrl = null;
  get("preview-image").removeAttribute("src");
  get("preview").hidden = true;
  currentNotChart = null;
  get("dropzone").hidden = false;
  showFileError("");
  showPanel("empty");
  get("choose-button").focus();
}

// ---------- Analyzing ----------

async function analyze() {
  if (!currentFile || activeRequest) return;
  if (currentNotChart) {
    showNotChart(currentNotChart);
    return;  // Not a chart: there is nothing to analyze.
  }
  if (currentQuality?.needsConfirmation && !qualityAcknowledged) {
    showPanel("quality");
    return;  // No API request until the visitor chooses Continue anyway.
  }

  latestSelection++;   // drop any file still being checked
  activeRequest = new AbortController();
  showFileError("");
  showPanel("loading");

  try {
    const result = await analyzeChart(
      currentFile, activeRequest, get("demo-scenario").value, get("model-select").value
    );
    if (result.notChart) {
      currentNotChart = result;  // no other model can analyze it either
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

function showResults({ modelVersion, isMock, scores, warnings, disclaimer, isMisleading, binaryScore, topCategories, conditionalCategories = false }) {
  // Conditional categories (SigLIP) only apply to a misleading chart: defend
  // the presentation even if an older API includes ungated warnings.
  // Independent heads (EfficientNet) keep their own warnings: both outputs are
  // shown side by side, even when they disagree.
  if (isMisleading === false && conditionalCategories) warnings = [];
  const count = warnings.length;
  const flagged = warnings.map((warning) => warning.category);

  showScoreSections(true);
  get("sample-tag").hidden = !isMock;
  showBinaryDecision(isMisleading, binaryScore, count === 0 ? topCategories : []);
  const inactive = isMisleading === false && conditionalCategories;
  get("category-scores-panel").hidden = inactive;
  get("inactive-category-scores").hidden = !inactive;
  get("inactive-category-scores").open = false;
  get("inactive-score-list").replaceChildren(
    ...(inactive ? scores.map((item) => createScoreRow(item, false)) : [])
  );
  get("category-score-explanation").textContent = conditionalCategories
    ? "Category scores describe possible issues assuming a misleading chart. They are not calibrated probabilities and do not override the overall decision. Multiple categories can be flagged."
    : "Each category score is independent. Multiple categories can be flagged; scores do not add up to 1 and are not calibrated probabilities.";
  get("inactive-score-explanation").textContent = conditionalCategories
    ? "No category has been assigned. This category head was trained only on misleading images, so its raw scores may be high even when the binary head is negative. These values are not applied to this result."
    : "No category has been assigned. These raw head scores do not override the model's negative overall decision and are not applied to this result.";
  get("issues").replaceChildren(...warnings.map(createWarning));
  get("all-scores").replaceChildren(
    ...scores.map((item) => createScoreRow(item, flagged.includes(item.category)))
  );
  get("api-disclaimer").textContent = disclaimer;
  get("model-version").textContent = modelVersion;

  if (isMisleading !== null) {
    // The binary decision comes from its own head: never infer it from the warnings.
    get("results-title").textContent = isMisleading ? "Likely misleading" : "Not flagged as misleading";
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
      const names = warnings.map((item) => item.category.name);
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
  get("sample-tag").hidden = !isMock;
  get("results-title").textContent = "This doesn't look like a chart";
  get("results-summary").textContent = `${message} (Chart score ${chartScore.toFixed(2)}.)`;
  get("api-disclaimer").textContent = disclaimer;
  get("model-version").textContent = modelVersion;
  showPanel("results");
}

// Hides the verdict, warnings and score lists, or shows the lists again.
function showScoreSections(visible) {
  if (!visible) {
    get("verdict").hidden = true;
    get("top-categories").hidden = true;
    get("inactive-category-scores").hidden = true;
  }
  get("issues").hidden = !visible;
  // showResults then decides again whether this panel is shown.
  get("category-scores-panel").hidden = !visible;
}

// The overall decision and the two top-ranked categories (SigLIP models only).
function showBinaryDecision(isMisleading, binaryScore, topCategories) {
  const hasBinary = isMisleading !== null;
  get("verdict").hidden = !hasBinary;
  get("top-categories").hidden = !hasBinary || !isMisleading || topCategories.length === 0;
  if (!hasBinary) return;

  get("verdict").className = isMisleading ? "verdict positive" : "verdict negative";
  get("verdict-label").textContent = isMisleading ? "Misleading" : "Not misleading";
  get("verdict-score").textContent = formatModelScore(binaryScore);
  get("verdict-score").title = `Raw model score: ${binaryScore}`;
  get("top-category-list").replaceChildren(
    ...topCategories.map((item) => createScoreRow(item, false))
  );
}

// Do not display near-extreme scores as exact certainty through rounding.
// This formats only the text; API values and thresholds are unchanged.
function formatModelScore(score) {
  if (score >= 0.9995) return ">0.999";
  if (score <= 0.0005) return "<0.001";
  if (score >= 0.4995 && score < 0.5) return "<0.500";
  return score.toFixed(3);
}

// One line in the list of all scores.
function createScoreRow({ category, score }, isFlagged) {
  const row = document.createElement("li");
  const name = document.createElement("span");
  const value = document.createElement("span");
  name.textContent = isFlagged ? `${category.name} (flagged)` : category.name;
  value.textContent = formatModelScore(score);
  value.title = `Raw model score: ${score}`;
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
  scoreValue.title = `Raw model score: ${score}`;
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

for (const id of ["choose-button", "replace-button", "error-replace-button", "quality-replace-button"]) {
  get(id).addEventListener("click", () => fileInput.click());
}
fileInput.addEventListener("change", () => {
  const files = [...fileInput.files];
  fileInput.value = "";   // lets the visitor choose the same file again
  selectFiles(files);
});
get("reset-button").addEventListener("click", reset);
get("another-button").addEventListener("click", reset);
get("analyze-button").addEventListener("click", analyze);
get("quality-continue-button").addEventListener("click", () => {
  if (!currentFile || activeRequest) return;
  qualityAcknowledged = true;  // Applies only to this selected file.
  analyze();
});
get("quality-back-button").addEventListener("click", () => showPanel("ready"));
get("retry-button").addEventListener("click", analyze);
get("cancel-button").addEventListener("click", () => activeRequest?.abort());

// Another model for the same chart: back to "Ready to analyze", chart kept.
get("model-select").addEventListener("change", () => {
  if (currentFile && !activeRequest && !currentNotChart) showPanel("ready");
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
    ...names.map((name) => new Option(name, name, false, name === defaultName))
  );
  get("model-choice").hidden = false;
});

get("max-size").textContent = formatSize(CONFIG.MAX_FILE_BYTES);
get("demo-bar").hidden = !CONFIG.USE_MOCK;
for (const category of CATEGORIES) {
  const item = document.createElement("li");
  item.append(createDrawing(category), category.name);
  get("mini-list").append(item);
}

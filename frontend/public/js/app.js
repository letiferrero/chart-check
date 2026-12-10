// Runs the main page, one step after the other:
//   1. is the image clear (resolution, blur)? If not: stop, check another chart.
//   2. is it a chart (chart detector)? If not: stop, or "analyze anyway".
//   3. analyze it -> results or error. Then, on request: compare the three
//      models on the same chart, or save the result as an image.

const get = (id) => document.getElementById(id);

const fileInput = get("file-input");
const chartPane = document.querySelector(".chart-pane");

let currentFile = null;      // the original file, sent to the API unchanged
let previewUrl = null;       // temporary address used to show the preview
let activeRequest = null;    // AbortController while an analysis is running
let readyToAnalyze = false;  // true once the image passed steps 1 and 2
let forceAnalyze = false;    // the visitor chose "Analyze anyway" after a "not a chart"
let latestSelection = 0;     // lets us ignore an older file that loads late
let availableModels = [];    // the API's models, in menu order
let defaultModel = "";       // the API's default model
let lastResult = null;       // the result on screen, for "Save result as image"
let compareRun = 0;          // lets us ignore a comparison for an older chart
let examples = [];           // real test charts offered as examples (media/examples.json)
const EXAMPLES_SHOWN = 10;   // examples shown before "Show all" (all ten today: two rows of five)

// ---------- Showing things ----------

// Which step of the stepper is done, running, failed or skipped, per panel.
const STEPS = {
  quality: { clear: "failed" },
  checking: { clear: "done", chart: "active" },
  ready: { clear: "done", chart: "done" },
  loading: { clear: "done", chart: "done", model: "active" },
  results: { clear: "done", chart: "done", model: "done" },
  notChart: { clear: "done", chart: "failed" },
  error: { clear: "done", chart: "done", model: "failed" },
};

function showStepper(name) {
  const states = STEPS[name];
  get("stepper").hidden = !states;
  for (const step of document.querySelectorAll("#stepper [data-step]")) {
    let state = states?.[step.dataset.step] ?? "";
    if (forceAnalyze && step.dataset.step === "chart" && state === "done") state = "skipped";
    step.dataset.state = state;
  }
}

// Shows one panel on the right: empty, ready, loading, results or error.
function showPanel(name, stepperName = name) {
  for (const panel of document.querySelectorAll("[data-panel]")) {
    panel.hidden = panel.dataset.panel !== name;
  }
  document.body.dataset.view = name;   // the layout follows it (styles.css)
  showStepper(name === "empty" ? null : stepperName);
  // The chart's buttons stay in place (only disabled while analyzing), so the
  // two cards at the top keep their size from step to step.
  for (const id of ["replace-button", "reset-button"]) get(id).disabled = name === "loading";
  get("examples").hidden = examples.length === 0;
  for (const id of ["demo-scenario", "model-select", "analyze-button", "retry-button"]) {
    get(id).disabled = name === "loading";
  }
  for (const button of document.querySelectorAll("#model-buttons button")) {
    button.disabled = name === "loading";
  }

  // Moves keyboard and screen-reader users to the new content.
  const heading = document.querySelector(`[data-panel="${name}"] h2[tabindex]`);
  if (heading) heading.focus({ preventScroll: true });

  // On small screens the panel is below the chart, so bring it into view.
  const isSmallScreen = window.matchMedia("(max-width: 900px)").matches;
  if (isSmallScreen && name !== "empty" && name !== "ready") {
    get("panel").scrollIntoView({ block: "start", behavior: "smooth" });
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

// autoAnalyze: go straight on to the analysis once the checks pass (examples).
// example: the entry of media/examples.json the file comes from, if any.
async function selectFiles(files, { autoAnalyze = false, example = null } = {}) {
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
  compareRun++;
  showFileError("");
  get("preview-image").src = url;
  get("file-name").textContent = file.name;
  get("file-size").textContent = formatSize(file.size);
  get("dropzone").hidden = true;
  get("preview").hidden = false;
  get("source-line").hidden = !example;
  if (example) get("source-link").href = example.source;

  // Step 1: a blurred or too small image goes no further.
  if (!quality.isClear) {
    get("quality-reasons").replaceChildren(...quality.issues.map((reason) => element("li", "", reason)));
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
  if (autoAnalyze) analyze();
}

function reset() {
  latestSelection++;
  compareRun++;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  currentFile = null;
  readyToAnalyze = false;
  forceAnalyze = false;
  lastResult = null;
  get("source-line").hidden = true;
  get("quality-reasons").replaceChildren();
  previewUrl = null;
  get("preview-image").removeAttribute("src");
  get("preview").hidden = true;
  get("dropzone").hidden = false;
  showFileError("");
  showPanel("empty");
  get("choose-button").focus();
}

// The categories the experts gave a chart, in words.
function expertLabel(example) {
  const names = example.labels.map((label) => findCategory(label)?.name ?? label);
  return names.length ? names.join(" + ") : "No issue";
}

// An example chart: fetched from the site, then handled like an upload.
async function loadExample(example) {
  if (activeRequest) return;
  chartPane.scrollIntoView({ block: "start", behavior: "smooth" });
  try {
    const response = await fetch(`media/${example.file}`);
    if (!response.ok) throw new Error(String(response.status));
    const blob = await response.blob();
    const name = example.file.split("/").pop();
    selectFiles([new File([blob], name, { type: "image/png" })], { autoAnalyze: true, example });
  } catch {
    showFileError("The example could not be loaded. Try again, or choose a file of your own.");
  }
}

// A screenshot pasted with Ctrl+V (or Cmd+V).
function pastedImage(event) {
  const items = [...(event.clipboardData?.items ?? [])];
  const item = items.find((entry) => entry.kind === "file" && /^image\/(png|jpeg)$/.test(entry.type));
  const blob = item?.getAsFile();
  if (!blob) return null;
  const extension = blob.type === "image/png" ? "png" : "jpg";
  return new File([blob], `pasted-chart.${extension}`, { type: blob.type });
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
  compareRun++;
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

// The headline and summary of a result, in words. Shared by the results panel,
// the model comparison and the saved image.
function describeResult({ scores, warnings, isMisleading, binaryScore, conditionalCategories = false }) {
  if (isMisleading === false && conditionalCategories) warnings = [];
  const count = warnings.length;

  // The most likely issue first.
  warnings = [...warnings].sort((a, b) => b.score - a.score);
  if (isMisleading !== null && isMisleading !== undefined) {
    const verdict = verdictFor(binaryScore);
    // The decision comes from the API (score ≥ 0.5): words follow the score band.
    let tone = verdict.tone;
    let title = verdict.title;
    if (isMisleading && binaryScore < THRESHOLD) { title = "Possibly misleading"; tone = "warn"; }
    if (!isMisleading && binaryScore >= THRESHOLD) { title = "Likely not misleading"; tone = "calm"; }

    let summary;
    if (isMisleading && count > 0) {
      // Each flagged category with its percentage, e.g. "Misrepresentation (97%)".
      const names = warnings.map((item) => `${item.category.name} (${formatPercent(item.score)})`);
      summary = count === 1
        ? `Potential issue: ${names[0]}.`
        : `Potential issue: ${names[0]}. Also possible: ${names.slice(1).join(", ")}.`;
    } else if (isMisleading) {
      summary = "The model flagged the chart as a whole, but no single category reached its threshold.";
    } else if (count > 0) {
      // Only possible with independent heads: say plainly that they disagree.
      const names = warnings.map((item) => item.category.name).join(", ");
      summary = `The model's overall decision is not misleading, but its separate category output flagged ${count === 1 ? "1 category" : `${count} categories`}: ${names}. ` +
        "The two outputs are independent and can disagree; check these categories yourself.";
    } else {
      summary = conditionalCategories
        ? "The model did not flag the chart, so no issue category is assigned. This does not prove that the chart is correct or free of design issues."
        : "The model did not flag the chart, and no category reached its threshold. This does not prove that the chart is correct or free of design issues.";
    }
    return { title, summary, tone, score: binaryScore, warnings };
  }

  // Older models: only category scores, no overall decision.
  if (count === 0) {
    return { title: "No issues flagged", tone: "ok", score: null, warnings,
      summary: `None of the ${scores.length} categories was flagged. This does not prove that the chart is correct or free of design issues.` };
  }
  return { title: count === 1 ? "1 potential issue" : `${count} potential issues`, tone: "flag", score: null, warnings,
    summary: "A score shows how strongly the model responded to a category. It is not a probability." };
}

function showResults(result) {
  const { modelVersion, isMock, scores, disclaimer, isMisleading, topCategories, conditionalCategories = false } = result;
  const described = describeResult(result);
  const warnings = described.warnings;
  const count = warnings.length;
  const flagged = warnings.map((warning) => warning.category);
  lastResult = { ...described, model: modelName(modelVersion), modelId: modelVersion };

  showScoreSections(true);
  get("force-button").hidden = true;
  get("download-button").hidden = false;
  get("forced-note").hidden = !forceAnalyze;
  get("sample-tag").hidden = !isMock;

  // The verdict: gauge and words, and a pointer to how reliable they are.
  get("verdict").dataset.tone = described.tone;
  get("results-title").textContent = described.title;
  get("results-summary").textContent = described.summary;
  get("gauge-box").replaceChildren(...(described.score === null ? [] : [createGauge(described.score, described.tone)]));
  get("verdict-eyebrow").textContent = "Overall verdict";
  get("score-note").hidden = described.score === null;
  showTopIssue(isMisleading, warnings);

  showTopCategories(isMisleading, count === 0 ? topCategories : []);
  const inactive = isMisleading === false && conditionalCategories;
  get("category-scores-panel").hidden = inactive;
  get("inactive-category-scores").hidden = !inactive;
  get("inactive-category-scores").open = false;
  get("inactive-score-list").replaceChildren(
    ...(inactive ? [...scores].sort((a, b) => b.score - a.score).map((item) => createScoreRow(item, false)) : [])
  );
  get("category-score-explanation").textContent = conditionalCategories
    ? "Each percentage is the model’s estimate that the issue is in the chart, if the chart is misleading. A chart can have several issues, so they do not add up to 100%."
    : "Each percentage is the model’s estimate that the issue is in the chart. A chart can have several issues, so they do not add up to 100%.";
  get("inactive-score-explanation").textContent = conditionalCategories
    ? "No category has been assigned. This category head was trained only on misleading images, so its raw scores may be high even when the binary head is negative. These values are not applied to this result."
    : "No category has been assigned. These raw head scores do not override the model's negative overall decision and are not applied to this result.";
  get("issues-box").hidden = count === 0;
  get("issues").replaceChildren(...warnings.map((warning) => createWarning(warning, modelVersion)));
  get("all-scores").replaceChildren(
    ...[...scores].sort((a, b) => b.score - a.score)
      .map((item) => createScoreRow(item, flagged.includes(item.category)))
  );
  get("api-disclaimer").textContent = disclaimer;
  get("model-version").textContent = modelName(modelVersion);
  get("model-version").title = modelVersion;
  resetCompare(!isMock && availableModels.length > 1);
  showPanel("results");
}

// The chart gate rejected the upload: say so, and show no scores at all.
function showNotChart({ modelVersion, isMock, chartScore, message, disclaimer }) {
  showScoreSections(false);
  lastResult = null;
  // The detector can be wrong: the visitor may ask for the analysis anyway.
  get("force-button").hidden = isMock;
  get("download-button").hidden = true;
  get("forced-note").hidden = true;
  get("sample-tag").hidden = !isMock;
  get("verdict").dataset.tone = "calm";
  get("gauge-box").replaceChildren();
  get("verdict-eyebrow").textContent = "Chart check";
  get("results-title").textContent = "This doesn't look like a chart";
  get("results-summary").textContent = `${message} (Chart score ${chartScore.toFixed(2)}.)`;
  get("score-note").hidden = true;
  showTopIssue(false, []);
  get("api-disclaimer").textContent = disclaimer;
  get("model-version").textContent = modelVersion;
  get("model-version").title = modelVersion;
  resetCompare(false);
  showPanel("results", "notChart");
}

// Hides the warnings and score lists, or shows the lists again.
function showScoreSections(visible) {
  if (!visible) {
    get("top-categories").hidden = true;
    get("inactive-category-scores").hidden = true;
  }
  // showResults then decides again whether these boxes are shown.
  get("issues-box").hidden = !visible;
  get("category-scores-panel").hidden = !visible;
}

// The two top-ranked categories, for a misleading chart where no category
// reached its threshold (models with a binary decision only).
function showTopCategories(isMisleading, topCategories) {
  get("top-categories").hidden = !isMisleading || topCategories.length === 0;
  if (get("top-categories").hidden) return;
  get("top-category-list").replaceChildren(
    ...topCategories.map((item) => createScoreRow(item, false))
  );
}

// A misleading chart with a named issue: the most likely one gets its own box,
// as large as the verdict, and the summary line under the verdict is hidden
// (it says the same in smaller type). Other results keep the summary line.
function showTopIssue(isMisleading, warnings) {
  const [top, ...others] = warnings;
  const shown = Boolean(isMisleading && top);
  get("issue-verdict").hidden = !shown;
  get("results-summary").hidden = shown;
  if (!shown) return;
  get("issue-name").textContent = top.category.name;
  get("issue-percent").textContent = formatPercent(top.score);
  get("issue-others").hidden = others.length === 0;
  get("issue-others").textContent = others.length
    ? `Also possible: ${others.map((item) => `${item.category.name} (${formatPercent(item.score)})`).join(", ")}`
    : "";
}

// One line in a list of scores: name, bar, percentage.
function createScoreRow({ category, score }, isFlagged) {
  const row = element("li", isFlagged ? "flagged" : "");
  const name = element("span", "score-name", isFlagged ? `${category.name} (flagged)` : category.name);
  const value = element("span", "score-value", formatPercent(score));
  value.title = `Model score: ${score}`;
  row.append(name, createMeter(score), value);
  return row;
}

// One card for a category the model named: what it is, how likely, what to check.
// textContent keeps API data from being read as HTML.
function createWarning({ category, score }, model) {
  const item = element("li", "issue-card");
  const strength = strengthFor(score);
  item.dataset.level = String(strength.level);

  const head = element("div", "issue-head");
  const titles = element("div", "issue-titles");
  titles.append(element("h4", "", category.name), element("p", "issue-strength", `${formatPercent(score)} likely`));
  const dots = element("span", "strength-dots");
  dots.setAttribute("aria-hidden", "true");
  for (let level = 1; level <= 3; level++) dots.append(element("span", level <= strength.level ? "on" : ""));
  head.append(createDrawing(category), titles, dots);

  const meaning = element("p", "issue-meaning");
  meaning.append(element("strong", "", "What it means: "), category.explanation);
  const check = element("p", "check");
  check.append(element("strong", "", "What to check: "), category.check);
  item.append(head, meaning, check);

  const more = element("a", "more-link", "Examples and the fixed version");
  more.href = `how-it-works.html#${categorySlug(category)}`;
  item.append(more);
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
  get("error-detail-list").replaceChildren(...details.map((line) => element("li", "", line)));

  // A problem with the file itself: another chart (the button on the left),
  // not a retry, is what helps, so "Try again" is not highlighted.
  get("retry-button").classList.toggle("primary", !fileProblem);
  showPanel("error");
}

// ---------- Comparing the three models ----------

function resetCompare(visible) {
  get("compare").hidden = !visible;
  get("compare-grid").hidden = true;
  get("compare-grid").replaceChildren();
  get("compare-summary").hidden = true;
  get("compare-button").hidden = false;
  get("compare-button").disabled = false;
}

function compareCard(model) {
  const card = element("div", "compare-card");
  card.dataset.state = "loading";
  if (model === (get("model-select").value || defaultModel)) card.classList.add("current");
  card.append(element("p", "compare-model", modelName(model)), element("p", "compare-status", "Analyzing…"));
  return card;
}

function fillCompareCard(card, result) {
  card.dataset.state = "done";
  if (result.notChart) {
    card.replaceChildren(card.firstChild, element("p", "compare-status", "Not analyzed: not a chart"));
    return null;
  }
  const described = describeResult(result);
  card.dataset.tone = described.tone;
  const issue = described.warnings[0];
  card.dataset.issue = issue ? issue.category.name : "";
  card.replaceChildren(
    card.firstChild,
    ...(described.score === null ? [] : [createGauge(described.score, described.tone, true)]),
    element("p", "compare-verdict", described.title),
    element("p", "compare-issue", issue ? `Top issue: ${issue.category.name}` : "No issue category named"),
  );
  return result.isMisleading ?? null;
}

async function compareModels() {
  if (!currentFile || activeRequest) return;
  const run = ++compareRun;
  const file = currentFile;
  const grid = get("compare-grid");
  const cards = availableModels.map(compareCard);
  get("compare-button").disabled = true;
  grid.replaceChildren(...cards);
  grid.hidden = false;
  get("compare-summary").hidden = true;

  const answers = await Promise.all(availableModels.map(async (model, index) => {
    try {
      const result = await analyzeChart(file, new AbortController(), get("demo-scenario").value, model, forceAnalyze);
      if (run !== compareRun) return undefined;
      const decision = fillCompareCard(cards[index], result);
      return { model, decision, issue: cards[index].dataset.issue || null };
    } catch (error) {
      if (run !== compareRun) return undefined;
      cards[index].dataset.state = "error";
      cards[index].replaceChildren(cards[index].firstChild, element("p", "compare-status",
        error instanceof AnalysisError ? error.title : "The analysis failed"));
      return { model, decision: null };
    }
  }));
  if (run !== compareRun) return;
  get("compare-button").hidden = true;
  get("compare-summary").textContent = agreementText(answers);
  get("compare-summary").hidden = false;
}

// What the comparison says. answers: [{ model, decision, issue }] with decision
// true (misleading), false (not misleading) or null (the model gave no answer: an
// error, or "not a chart"), and issue the top issue named, if any. Agreement is
// about the verdict only; when the models call the chart misleading, the text
// says whether they also name the same issue. The test-chart figures describe the three recorded
// website models answering together (EVIDENCE.agreement.models), so they are
// shown only when exactly those models all answered.
function agreementText(answers) {
  const known = answers.filter((answer) => answer.decision === true || answer.decision === false);
  const missing = answers.filter((answer) => !known.includes(answer)).map((answer) => modelName(answer.model));
  const missingText = missing.length
    ? ` ${listNames(missing)} gave no answer, so this is not a full comparison.`
    : "";
  if (known.length < 2) return "Not enough models answered to compare them." + missingText;

  const agree = known.every((answer) => answer.decision === known[0].decision);
  const agreement = typeof EVIDENCE !== "undefined" ? EVIDENCE.agreement : null;
  const recorded = agreement?.models ?? [];
  const sameModels = missing.length === 0 && recorded.length === known.length &&
    recorded.every((model) => known.some((answer) => answer.model === model));
  const who = missing.length ? `The ${known.length} models that answered` : "The models";
  const issues = agree && known[0].decision === true ? issueAgreementText(known) : "";
  if (!agreement || !sameModels) {
    return `${who} ${agree ? "agree" : "disagree"} on the overall verdict.` + issues + missingText;
  }

  return agree
    ? `The models agree on the overall verdict. On our test charts, when all three gave the same verdict, ` +
      `it was right ${percent(Math.round(agreement.agreeAccuracy * agreement.agreeCharts), agreement.agreeCharts)}% ` +
      `of the time (${agreement.agreeCharts} of ${EVIDENCE.charts} charts).` + issues
    : `The models disagree on the overall verdict, so treat this result with extra care. On our test charts, ` +
      `when they disagreed, the default model was right only ${percent(Math.round(agreement.disagreeAccuracy * agreement.disagreeCharts), agreement.disagreeCharts)}% ` +
      `of the time (${agreement.disagreeCharts} of ${EVIDENCE.charts} charts).`;
}

// All the models call the chart misleading: do they also point to the same issue?
// The agreement figures are about the verdict, so this is said apart.
function issueAgreementText(known) {
  const names = known.map((answer) => answer.issue);
  if (names.every((name) => name && name === names[0])) {
    return ` They also name the same top issue, ${names[0]}; the figures above are about the verdict only.`;
  }
  return " They do not name the same issue, though: agreeing on the verdict does not confirm any of the issues.";
}

function listNames(names) {
  return names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;
}

// ---------- Buttons, drag & drop, paste ----------

for (const id of ["choose-button", "replace-button"]) {
  get(id).addEventListener("click", () => fileInput.click());
}
fileInput.addEventListener("change", () => {
  const files = [...fileInput.files];
  fileInput.value = "";   // lets the visitor choose the same file again
  selectFiles(files);
});
get("reset-button").addEventListener("click", reset);
get("analyze-button").addEventListener("click", analyze);
get("force-button").addEventListener("click", () => {
  if (!currentFile || activeRequest) return;
  forceAnalyze = true;     // kept for this file, also if another model is chosen
  readyToAnalyze = true;
  analyze();
});
get("retry-button").addEventListener("click", analyze);
get("cancel-button").addEventListener("click", () => activeRequest?.abort());
get("compare-button").addEventListener("click", compareModels);
get("download-button").addEventListener("click", () => {
  if (lastResult && previewUrl) saveResultImage(lastResult, previewUrl);
});

// Another model for the same chart. After a result: analyze again at once with
// it. Before: back to "Ready to analyze", chart kept.
get("model-select").addEventListener("change", () => {
  if (!currentFile || activeRequest || !readyToAnalyze) return;
  if (document.body.dataset.view === "results") analyze();
  else showPanel("ready");
});

// The model buttons: one per model, in the order of CONFIG.MODEL_NAMES.
// A click chooses the model in the hidden select, which the rest of the page reads.
function showModelButtons() {
  const select = get("model-select");
  get("model-buttons").replaceChildren(...availableModels.map((id) => {
    const info = CONFIG.MODEL_NAMES?.find((item) => item.id === id);
    const button = element("button", "segment");
    button.type = "button";
    button.dataset.model = id;
    button.title = modelName(id);
    button.append(element("span", "segment-name", info?.short ?? modelName(id)));
    if (info?.kind) button.append(element("span", "segment-kind", info.kind));
    button.addEventListener("click", () => {
      if (select.value === id) return;
      select.value = id;
      markChosenModel();
      select.dispatchEvent(new Event("change"));
    });
    return button;
  }));
  markChosenModel();
}

function markChosenModel() {
  for (const button of document.querySelectorAll("#model-buttons button")) {
    button.setAttribute("aria-pressed", String(button.dataset.model === get("model-select").value));
  }
}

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
window.addEventListener("paste", (event) => {
  const file = pastedImage(event);
  if (!file) return;
  event.preventDefault();
  selectFiles([file]);
});

// ---------- First load ----------

// The model list is shown only when the API offers models to choose from.
// The API's default model is chosen at first.
fetchModels().then(({ names, default: defaultName }) => {
  if (names.length === 0) return;
  availableModels = orderModels(names);
  defaultModel = defaultName ?? "";
  const select = get("model-select");
  select.replaceChildren(
    ...availableModels.map((name) => new Option(modelName(name), name, false, name === defaultName))
  );
  showModelButtons();
  get("model-choice").hidden = false;
});

get("max-size").textContent = formatSize(CONFIG.MAX_FILE_BYTES);
get("min-resolution").textContent =
  `${QUALITY_POLICY.minLongSide} pixels on the longer side and ${QUALITY_POLICY.minShortSide} on the shorter side`;
get("demo-bar").hidden = !CONFIG.USE_MOCK;
for (const category of CATEGORIES) {
  const item = element("li");
  const link = element("a");
  link.href = `how-it-works.html#${categorySlug(category)}`;
  link.append(createDrawing(category), element("span", "", category.name));
  item.append(link);
  get("mini-list").append(item);
}
// The real example charts: shown only if the site can serve them.
function exampleButton(example) {
  const item = element("li");
  const button = element("button", "example");
  button.type = "button";
  const image = element("img");
  image.src = `media/${example.file}`;
  image.alt = "";
  image.loading = "lazy";
  const type = example.chartType?.[0] ?? "chart";
  const title = type.charAt(0).toUpperCase() + type.slice(1);
  // The experts' label alone (the note above the list says who labelled them).
  const tag = expertLabel(example);
  button.append(image, element("span", "example-title", title), element("span", "example-tag", tag));
  button.addEventListener("click", () => loadExample(example));
  item.append(button);
  return item;
}

function showExamples(all) {
  get("example-list").replaceChildren(...(all ? examples : examples.slice(0, EXAMPLES_SHOWN)).map(exampleButton));
  get("more-examples").hidden = all || examples.length <= EXAMPLES_SHOWN;
  get("more-examples").textContent = `Show all ${examples.length} charts`;
}

get("more-examples").addEventListener("click", () => showExamples(true));

// "Try an example", beside "Choose a file": a real chart at random, never the
// same one twice in a row.
let lastExample = null;
get("example-button").addEventListener("click", () => {
  const pool = examples.length > 1 ? examples.filter((item) => item !== lastExample) : examples;
  if (pool.length === 0) return;
  lastExample = pool[Math.floor(Math.random() * pool.length)];
  loadExample(lastExample);
});
if (typeof fetch === "function") {
  fetch("media/examples.json")
    .then((response) => (response.ok ? response.json() : []))
    .then((list) => {
      examples = Array.isArray(list) ? list.filter((item) => item && item.file && Array.isArray(item.labels)) : [];
      showExamples(false);
      get("examples").hidden = examples.length === 0;
      get("example-button").hidden = get("examples-jump").hidden = examples.length === 0;
    })
    .catch(() => {});
}

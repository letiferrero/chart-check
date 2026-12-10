// How it works: the sample result, the score playground, the flip cards of the
// twelve issues and the three model cards.

const $ = (id) => document.getElementById(id);
const DEFAULT_MODEL = "siglip_sequential_10k_real_binary";

const MODEL_TEXT = {
  siglip_sequential_10k_real_binary: {
    short: "SigLIP",
    text: "A vision-language model, pre-trained on a very large collection of images with their captions. " +
      "We trained it further on 10,000 synthetic charts, then on 1,708 real ones. The most accurate of the three.",
  },
  efficientnet_b0_sequential_10k_real: {
    short: "EfficientNet",
    text: "An image-recognition network pre-trained on everyday photos (ImageNet), then trained like SigLIP: " +
      "10,000 synthetic charts first, real charts after.",
  },
  cnn_from_scratch_real_only: {
    short: "CNN",
    text: "A small network we built and trained from scratch on the 1,708 real charts only. " +
      "The baseline: what can be learned without any pre-training.",
  },
};

// From the most to the least accurate: the order of MODEL_TEXT.
function modelIds() {
  return Object.keys(MODEL_TEXT).filter((id) => EVIDENCE.models[id]);
}

function modelLabel(id) {
  return CONFIG.MODEL_NAMES?.find((item) => item.id === id)?.name ?? id;
}

// ---------- The sample result, with numbered callouts beside it ----------

function sampleResult() {
  const score = 0.94;
  const verdict = verdictFor(score);
  const box = element("div", "verdict");
  box.dataset.tone = verdict.tone;
  const text = element("div", "verdict-text");
  text.append(element("p", "eyebrow", "① Overall verdict"),
    element("h3", "", verdict.title));
  box.append(createGauge(score, verdict.tone, true), text);

  const band = binaryEvidence(DEFAULT_MODEL, score);
  const evidence = element("div", "evidence");
  evidence.append(...createBinaryEvidence(band, "② How reliable is this verdict?"));

  const category = findCategory("truncated axis");
  const card = element("div", "issue-card");
  card.dataset.level = "2";
  const head = element("div", "issue-head");
  const titles = element("div", "issue-titles");
  titles.append(element("h4", "", `③ ${category.name}`), element("p", "issue-strength", "82% likely"));
  const dots = element("span", "strength-dots");
  for (let level = 1; level <= 3; level++) dots.append(element("span", level <= 2 ? "on" : ""));
  head.append(createDrawing(category), titles, dots);
  const meaning = element("p", "issue-meaning");
  meaning.append(element("strong", "", "What it means: "), category.explanation);
  card.append(head, meaning);

  const compare = element("p", "compare-summary", "④ Compare models: all three give the same verdict.");
  $("sample-result").replaceChildren(box, evidence, card, compare);
}

// ---------- The score playground ----------

let playModel = DEFAULT_MODEL;

function updatePlayground() {
  const score = Number($("play-slider").value);
  const verdict = verdictFor(score);
  $("play-verdict").dataset.tone = verdict.tone;
  $("play-gauge").replaceChildren(createGauge(score, verdict.tone, true));
  $("play-word").textContent = `The model’s estimate: ${Math.round(score * 100)}%`;
  $("play-title").textContent = verdict.title;
  const band = binaryEvidence(playModel, score);
  $("play-evidence").replaceChildren(...createBinaryEvidence(band, `${modelLabel(playModel)} on our test charts`));
}

function modelTabs() {
  const tabs = modelIds().map((id) => {
    const button = element("button", "", MODEL_TEXT[id]?.short ?? modelLabel(id));
    button.type = "button";
    button.setAttribute("aria-pressed", String(id === playModel));
    button.addEventListener("click", () => {
      playModel = id;
      for (const other of $("model-tabs").children) other.setAttribute("aria-pressed", String(other === button));
      updatePlayground();
    });
    return button;
  });
  $("model-tabs").replaceChildren(...tabs);
  $("play-slider").addEventListener("input", updatePlayground);
}

// ---------- The five verdicts and the estimates behind them ----------

function verdictLevels() {
  $("verdict-levels").replaceChildren(...VERDICT_LEVELS.map((level) => {
    const item = element("li");
    item.dataset.tone = level.tone;
    item.append(element("strong", "", level.title), element("span", "", `estimate of ${levelRange(level)}`));
    return item;
  }));
}

// ---------- The twelve issues, as flip cards ----------

function flipFace(category, fixed) {
  const face = element("span", fixed ? "flip-face flip-back" : "flip-face flip-front");
  face.append(element("span", "tag", fixed ? "Drawn fairly" : "The issue"), createDrawing(category, fixed),
    element("h3", "", category.name));
  if (fixed) {
    face.append(element("p", "", category.fixedNote));
    const check = element("p");
    check.append(element("strong", "", "What to check: "), category.check);
    face.append(check, element("span", "flip-hint", "↺ Back to the issue"));
  } else {
    face.append(element("p", "", category.explanation), element("span", "flip-hint", "↻ See it drawn fairly"));
  }
  return face;
}

function categoryCards() {
  for (const category of CATEGORIES) {
    const item = element("li", "flip");
    item.id = categorySlug(category);
    const button = element("button", "flip-button");
    button.type = "button";
    button.setAttribute("aria-pressed", "false");
    button.setAttribute("aria-label", `${category.name}. ${category.explanation} Press to see it drawn fairly.`);
    const inner = element("span", "flip-inner");
    inner.append(flipFace(category, false), flipFace(category, true));
    button.append(inner);
    button.addEventListener("click", () => {
      const flipped = item.classList.toggle("flipped");
      button.setAttribute("aria-pressed", String(flipped));
    });
    item.append(button);
    $("category-list").append(item);
  }
  // Arriving from a result ("Examples and the fixed version"): show that card.
  const target = location.hash ? document.getElementById(location.hash.slice(1)) : null;
  if (target?.classList.contains("flip")) {
    target.classList.add("highlight");
    target.closest(".reveal")?.classList.add("visible");
    setTimeout(() => target.scrollIntoView({ block: "center" }), 50);
  }
}

// ---------- The three models ----------

function stat(value, text) {
  const item = element("li");
  item.append(element("strong", "", `${Math.round(value * 100)} in 100`), text, createMeter(value));
  return item;
}

function modelCards() {
  const cards = modelIds().map((id) => {
    const evidence = EVIDENCE.models[id];
    const card = element("article", "card model-card");
    if (id === DEFAULT_MODEL) card.append(element("span", "badge", "Default"));
    card.append(element("h3", "", modelLabel(id)), element("p", "", MODEL_TEXT[id]?.text ?? ""));
    const stats = element("ul", "model-stats");
    stats.append(
      stat(evidence.accuracy, "test charts judged correctly"),
      stat(evidence.precision, "right when it says “misleading”"),
      stat(evidence.recall, "misleading charts caught"),
    );
    card.append(stats);
    return card;
  });
  $("model-cards").replaceChildren(...cards);
}

// ---------- Scroll reveal ----------

function reveal() {
  const sections = document.querySelectorAll(".reveal");
  if (!("IntersectionObserver" in window)) {
    for (const section of sections) section.classList.add("visible");
    return;
  }
  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (entry.isIntersecting) {
        entry.target.classList.add("visible");
        observer.unobserve(entry.target);
      }
    }
  }, { threshold: 0.08 });
  for (const section of sections) observer.observe(section);
}

$("agree-accuracy").textContent = `${Math.round(EVIDENCE.agreement.agreeAccuracy * 100)}%`;
$("disagree-accuracy").textContent = `${Math.round(EVIDENCE.agreement.disagreeAccuracy * 100)}%`;
sampleResult();
verdictLevels();
modelTabs();
updatePlayground();
categoryCards();
modelCards();
reveal();

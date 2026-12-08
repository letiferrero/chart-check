// Spot the issue: a short quiz on real Misviz charts (media/quiz.json, served
// from a private bucket, see scripts/site_media.py). For each chart the
// visitor picks an issue, or "nothing", then sees the experts' label and
// SigLIP's answer.

const ROUNDS = 8;
const FAIR = "Nothing: it's drawn fairly";
const MODEL_NAME = "Our model (SigLIP)";
const byId = (id) => document.getElementById(id);

let pool = [];
let rounds = [];
let round = 0;
let score = 0;
let modelScore = 0;

function shuffle(items) {
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

// The right answer: the experts' category, or FAIR for a chart with none.
function answerOf(chart) {
  return chart.labels.length ? findCategory(chart.labels[0]) : null;
}

// Did SigLIP give the experts' answer (decision, and top category if misleading)?
function modelRight(chart) {
  const model = chart.model;
  if (!model) return false;
  const misleading = model.score >= THRESHOLD;
  return chart.labels.length ? misleading && chart.labels.includes(model.category) : !misleading;
}

function start() {
  rounds = shuffle(pool).slice(0, ROUNDS);
  round = 0;
  score = 0;
  modelScore = 0;
  byId("quiz-end").hidden = true;
  byId("quiz-play").hidden = false;
  show();
}

function scoreText() {
  return `You ${score} · Model ${modelScore}`;
}

function show() {
  const chart = rounds[round];
  const answer = answerOf(chart);
  byId("quiz-count").textContent = `Chart ${round + 1} of ${rounds.length}`;
  byId("quiz-score").textContent = scoreText();
  byId("quiz-bar").style.setProperty("--done", `${(100 * round) / rounds.length}%`);
  byId("quiz-image").src = `media/${chart.file}`;

  // Three wrong answers: categories the chart does not have, and "fair" when it is not.
  const wrong = shuffle(CATEGORIES.filter((category) => !chart.labels.includes(category.label)))
    .slice(0, answer ? 2 : 3).map((category) => category.name);
  const options = shuffle([answer ? answer.name : FAIR, ...wrong, ...(answer ? [FAIR] : [])]);
  byId("quiz-options").replaceChildren(...options.map((text) => {
    const button = element("button", "", text);
    button.type = "button";
    button.addEventListener("click", () => choose(text, button));
    return button;
  }));
  byId("quiz-feedback").hidden = true;
  if (round > 0) byId("quiz-question").focus({ preventScroll: true });
}

function choose(text, button) {
  const chart = rounds[round];
  const answer = answerOf(chart);
  const rightText = answer ? answer.name : FAIR;
  const right = text === rightText;
  if (right) score++;
  if (modelRight(chart)) modelScore++;
  for (const option of byId("quiz-options").children) {
    option.disabled = true;
    if (option.textContent === rightText) option.classList.add("right");
  }
  if (!right) button.classList.add("wrong");

  const feedback = byId("quiz-feedback");
  feedback.dataset.tone = right ? "ok" : "flag";
  byId("feedback-drawing").replaceChildren(...(answer ? [createDrawing(answer)] : []));
  byId("feedback-title").textContent = answer
    ? (right ? `Right: ${answer.name}` : `Not quite: the experts said ${answer.name}`)
    : (right ? "Right: nothing misleading here" : "Not quite: the experts found nothing misleading");
  byId("feedback-text").textContent = answer
    ? answer.explanation
    : "Some charts are simply drawn fairly. Being suspicious of everything is not the goal either.";

  const model = chart.model;
  const modelLine = [element("strong", "", `${MODEL_NAME}: `)];
  if (model) {
    const misleading = model.score >= THRESHOLD;
    const category = findCategory(model.category);
    modelLine.push(misleading
      ? `misleading (score ${formatModelScore(model.score)}), most likely issue: ${category?.name ?? model.category}.`
      : `not misleading (score ${formatModelScore(model.score)}).`,
    modelRight(chart) ? " It agrees with the experts." : " It does not agree with the experts.");
  } else {
    modelLine.push("no recorded answer for this chart.");
  }
  byId("feedback-model").replaceChildren(...modelLine);
  byId("feedback-check").replaceChildren(...(answer
    ? [element("strong", "", "On a real chart, check: "), answer.check]
    : []));
  byId("feedback-source").href = chart.source;
  byId("next-button").textContent = round + 1 < rounds.length ? "Next chart" : "See my score";
  byId("quiz-score").textContent = scoreText();
  feedback.hidden = false;
  byId("next-button").focus({ preventScroll: true });
  feedback.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function finish() {
  const total = rounds.length;
  byId("quiz-bar").style.setProperty("--done", "100%");
  byId("quiz-play").hidden = true;
  byId("quiz-end").hidden = false;
  byId("end-score").textContent = `${score} / ${total}`;
  byId("end-title").textContent = score > modelScore
    ? "You beat the model!"
    : score === modelScore ? "A draw with the model" : "The model wins this time";
  const accuracy = typeof EVIDENCE !== "undefined"
    ? EVIDENCE.models.siglip_sequential_10k_real_binary?.accuracy : null;
  byId("end-text").textContent =
    `The model scored ${modelScore} / ${total}. To be fair to you: we picked charts it handles well. ` +
    (accuracy ? `On all ${EVIDENCE.charts} of our test charts it judges ${Math.round(accuracy * 100)} in 100 correctly.` : "");
  byId("end-title").focus({ preventScroll: true });
}

byId("next-button").addEventListener("click", () => {
  round++;
  if (round < rounds.length) show();
  else finish();
});
byId("again-button").addEventListener("click", start);

fetch("media/quiz.json")
  .then((response) => (response.ok ? response.json() : Promise.reject(new Error(String(response.status)))))
  .then((list) => {
    pool = list.filter((chart) => chart && chart.file && Array.isArray(chart.labels));
    if (pool.length === 0) throw new Error("empty quiz");
    start();
  })
  .catch(() => {
    byId("quiz-play").replaceChildren(element("h2", "", "The quiz could not be loaded"),
      element("p", "", "Try again in a moment."));
  });

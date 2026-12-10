// Spot the issue: a short quiz on real Misviz charts (media/quiz.json, served
// from a private bucket, see scripts/site_media.py). Each game draws five
// charts from the pool, charts not seen yet first; for each one the visitor picks an issue, or "nothing",
// then sees the experts' label and SigLIP's answer. Answered charts can be
// looked at again with Previous / Next, also from the final score.

const ROUNDS = 5;
const FAIR = "Nothing: it's drawn fairly";
const MODEL_NAME = "Our model (SigLIP)";
const byId = (id) => document.getElementById(id);

let pool = [];
let rounds = [];          // [{ chart, options, choice }], choice null until answered
let round = 0;            // the chart on screen
let lastIds = new Set();  // the previous game's charts
let seenIds = new Set();  // every chart shown since the page opened

function shuffle(items) {
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

// The right answer: the experts' category, or null for a chart with none.
function answerOf(chart) {
  return chart.labels.length ? findCategory(chart.labels[0]) : null;
}

function rightText(chart) {
  const answer = answerOf(chart);
  return answer ? answer.name : FAIR;
}

// Did SigLIP give the experts' answer (decision, and top category if misleading)?
function modelRight(chart) {
  const model = chart.model;
  if (!model) return false;
  const misleading = model.score >= THRESHOLD;
  return chart.labels.length ? misleading && chart.labels.includes(model.category) : !misleading;
}

// One game: usually one chart drawn fairly, sometimes two, the rest with an
// issue (issues may repeat). Charts not seen yet come first, then charts seen
// before, and the charts of the game just played only when nothing else is left.
function pickRounds(list, count = ROUNDS, seen = new Set(), last = new Set()) {
  const rank = (c) => (last.has(c.id) ? 2 : seen.has(c.id) ? 1 : 0);
  const firstFresh = (charts) => [0, 1, 2].flatMap((r) => shuffle(charts.filter((c) => rank(c) === r)));
  const fair = firstFresh(list.filter((chart) => !chart.labels.length));
  const flawed = firstFresh(list.filter((chart) => chart.labels.length));
  const fairCount = Math.min(fair.length, Math.random() < 0.2 ? 2 : 1);
  const picked = [...fair.slice(0, fairCount), ...flawed.slice(0, count - fairCount)];
  picked.push(...fair.slice(fairCount, fairCount + count - picked.length));
  return shuffle(picked);
}

// Four answers: the right one, "fair" when it is not, and categories the chart does not have.
function optionsFor(chart) {
  const answer = answerOf(chart);
  const wrong = shuffle(CATEGORIES.filter((category) => !chart.labels.includes(category.label)))
    .slice(0, answer ? 2 : 3).map((category) => category.name);
  return shuffle([answer ? answer.name : FAIR, ...wrong, ...(answer ? [FAIR] : [])]);
}

function tally() {
  const answered = rounds.filter((item) => item.choice !== null);
  return {
    answered: answered.length,
    you: answered.filter((item) => item.choice === rightText(item.chart)).length,
    model: answered.filter((item) => modelRight(item.chart)).length,
  };
}

function start() {
  // Everything seen: start over, still leaving out the game just played.
  if (pool.length - seenIds.size < ROUNDS) seenIds = new Set(lastIds);
  const picked = pickRounds(pool, ROUNDS, seenIds, lastIds);
  lastIds = new Set(picked.map((chart) => chart.id));
  for (const id of lastIds) seenIds.add(id);
  rounds = picked.map((chart) => ({ chart, options: optionsFor(chart), choice: null }));
  round = 0;
  byId("quiz-end").hidden = true;
  byId("quiz-play").hidden = false;
  show();
}

function showTally() {
  const { answered, you, model } = tally();
  byId("tally-you").textContent = String(you);
  byId("tally-model").textContent = String(model);
  byId("quiz-tally").setAttribute("aria-label",
    `Right answers so far: you ${you}, the model ${model}, out of ${answered}`);
  byId("quiz-bar").style.setProperty("--done", `${(100 * answered) / rounds.length}%`);
}

// The chart, its number and its answers change together: the new image is
// loaded first, and until then the previous chart stays with its own answers
// (locked), so nobody can answer the wrong chart. The next image is fetched ahead.
let showRun = 0;
function show() {
  const run = ++showRun;
  const src = `media/${rounds[round].chart.file}`;
  const image = byId("quiz-image");
  if (typeof Image === "undefined" || image.getAttribute?.("src") === src) {
    render();
    return;
  }
  for (const option of byId("quiz-options").children) option.disabled = true;
  byId("quiz-play").dataset.loading = "true";
  byId("next-button").disabled = byId("prev-button").disabled = true;
  const next = new Image();
  next.src = src;
  const ready = next.decode ? next.decode() : Promise.resolve();
  ready.catch(() => {}).then(() => {
    if (run !== showRun) return;
    image.src = src;
    render();
  });
}

function render() {
  const item = rounds[round];
  delete byId("quiz-play").dataset.loading;
  byId("next-button").disabled = byId("prev-button").disabled = false;
  byId("quiz-count").textContent = `Chart ${round + 1} of ${rounds.length}`;
  if (typeof Image !== "undefined") {
    byId("quiz-image").src = `media/${item.chart.file}`;
    const upcoming = rounds[round + 1];
    if (upcoming) new Image().src = `media/${upcoming.chart.file}`;
  }
  byId("quiz-options").replaceChildren(...item.options.map(optionButton));
  showTally();
  if (item.choice === null) {
    byId("quiz-feedback").hidden = true;
  } else {
    showAnswer(item, false);
  }
  showNav();
}

// An answer: the issue's name, with a few everyday words under it.
function optionButton(text) {
  const button = element("button");
  button.type = "button";
  button.dataset.answer = text;
  const category = CATEGORIES.find((c) => c.name === text);
  button.append(element("span", "option-name", text),
    ...(category?.plain ? [element("span", "option-plain", category.plain)] : []));
  button.addEventListener("click", () => choose(text));
  return button;
}

function showNav() {
  const answered = rounds[round].choice !== null;
  byId("prev-button").hidden = round === 0;
  byId("next-button").hidden = !answered;
  byId("next-button").textContent = round + 1 < rounds.length ? "Next chart →" : "See my score";
}

function choose(text) {
  const item = rounds[round];
  if (item.choice !== null) return;
  item.choice = text;
  showTally();
  showAnswer(item, true);
  showNav();
  byId("next-button").focus({ preventScroll: true });
  byId("quiz-feedback").scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function showAnswer(item, justAnswered) {
  const { chart, choice } = item;
  const answer = answerOf(chart);
  const correct = rightText(chart);
  const right = choice === correct;
  for (const option of byId("quiz-options").children) {
    option.disabled = true;
    if (option.dataset.answer === correct) option.classList.add("right");
    if (!right && option.dataset.answer === choice) {
      option.classList.add("wrong");
      if (justAnswered) option.classList.add("just");
    }
  }

  const feedback = byId("quiz-feedback");
  feedback.dataset.tone = right ? "ok" : "flag";
  byId("feedback-drawing").replaceChildren(...(answer ? [createDrawing(answer)] : []));
  byId("feedback-title").textContent = answer
    ? (right ? `Right: ${answer.name}` : `Not quite: the experts said ${answer.name}`)
    : (right ? "Right: nothing misleading here" : "Not quite: the experts found nothing misleading");
  // The sentence about this very chart, when there is one; else the general one.
  byId("feedback-text").textContent = chart.note || (answer
    ? answer.explanation
    : "Nothing here bends the data: the scale, the order and the shapes match the numbers.");

  const model = chart.model;
  const modelLine = [element("strong", "", `${MODEL_NAME}: `)];
  if (model) {
    const misleading = model.score >= THRESHOLD;
    const category = findCategory(model.category);
    modelLine.push(misleading
      ? `${verdictFor(model.score).title.toLowerCase()}, most likely issue: ${category?.name ?? model.category}.`
      : `${verdictFor(model.score).title.toLowerCase()}.`,
    modelRight(chart) ? " Right, like the experts." : " Not what the experts said.");
  } else {
    modelLine.push("no recorded answer for this chart.");
  }
  byId("feedback-model").replaceChildren(...modelLine);
  byId("feedback-check").replaceChildren(...(answer
    ? [element("strong", "", "On a real chart, check: "), answer.check]
    : []));
  byId("feedback-source").href = chart.source;
  feedback.hidden = false;
}

// This game's charts by right answer: the issues you got (with how many times),
// and each one you missed with what you said instead.
function summary() {
  const spotted = new Map();
  const missed = [];
  for (const { chart, choice } of rounds) {
    const correct = rightText(chart);
    const category = answerOf(chart);
    if (choice === correct) {
      const seen = spotted.get(correct) ?? { category, count: 0 };
      seen.count++;
      spotted.set(correct, seen);
    } else {
      missed.push({ correct, choice, category });
    }
  }
  return { spotted, missed };
}

function issueName(text) {
  return text === FAIR ? "Drawn fairly" : text;
}

function issueLink(text, category) {
  if (!category) return element("span", "", issueName(text));
  const link = element("a", "", text);
  link.href = `how-it-works.html#${categorySlug(category)}`;
  return link;
}

function finish() {
  const { you, model } = tally();
  const total = rounds.length;
  byId("quiz-bar").style.setProperty("--done", "100%");
  byId("quiz-play").hidden = true;
  byId("quiz-end").hidden = false;
  byId("end-you").textContent = `${you} / ${total}`;
  byId("end-model").textContent = `${model} / ${total}`;
  byId("end-title").textContent = you > model ? "You beat the model"
    : you === model ? "A draw with the model" : "The model wins";

  const { spotted, missed } = summary();
  byId("end-spotted").hidden = spotted.size === 0;
  byId("end-spotted-list").replaceChildren(...[...spotted].map(([text, { category, count }]) => {
    const item = element("li");
    item.append(issueLink(text, category));
    if (count > 1) item.append(element("span", "times", ` ×${count}`));
    return item;
  }));
  byId("end-missed").hidden = missed.length === 0;
  byId("end-missed-list").replaceChildren(...missed.map(({ correct, choice, category }) => {
    const item = element("li");
    item.append(issueLink(correct, category), element("span", "said", ` · you said: ${issueName(choice)}`));
    return item;
  }));

  const modelShare = Math.round((100 * pool.filter(modelRight).length) / pool.length);
  byId("end-text").textContent =
    `Over many games the model gets about ${modelShare}% of these charts right: ` +
    `to beat it, you need about ${Math.round(modelShare / 10)} right answers in 10.`;
  byId("end-title").focus({ preventScroll: true });
}

byId("next-button").addEventListener("click", () => {
  if (round + 1 < rounds.length) {
    round++;
    show();
    byId("quiz-question").focus({ preventScroll: true });
  } else {
    finish();
  }
});
byId("prev-button").addEventListener("click", () => {
  if (round > 0) round--;
  show();
});
byId("review-button").addEventListener("click", () => {
  round = rounds.length - 1;
  byId("quiz-end").hidden = true;
  byId("quiz-play").hidden = false;
  show();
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

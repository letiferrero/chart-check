// Spot the issue: a short quiz on the twelve category sketches. The red marks
// of each sketch stay hidden until the visitor answers.

const ROUNDS = 8;
const byId = (id) => document.getElementById(id);

let rounds = [];
let round = 0;
let score = 0;

function shuffle(items) {
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function start() {
  rounds = shuffle(CATEGORIES).slice(0, ROUNDS);
  round = 0;
  score = 0;
  byId("quiz-end").hidden = true;
  byId("quiz-play").hidden = false;
  show();
}

function show() {
  const answer = rounds[round];
  byId("quiz-count").textContent = `Chart ${round + 1} of ${ROUNDS}`;
  byId("quiz-score").textContent = `${score} correct`;
  byId("quiz-bar").style.setProperty("--done", `${(100 * round) / ROUNDS}%`);

  const drawing = createDrawing(answer);
  drawing.classList.add("hide-flags");
  byId("quiz-figure").replaceChildren(drawing);

  const others = shuffle(CATEGORIES.filter((category) => category !== answer)).slice(0, 3);
  const buttons = shuffle([answer, ...others]).map((category) => {
    const button = element("button", "", category.name);
    button.type = "button";
    button.addEventListener("click", () => choose(category, button));
    return button;
  });
  byId("quiz-options").replaceChildren(...buttons);
  byId("quiz-feedback").hidden = true;
  if (round > 0) byId("quiz-question").focus({ preventScroll: true });
}

function choose(category, button) {
  const answer = rounds[round];
  const right = category === answer;
  if (right) score++;
  for (const option of byId("quiz-options").children) {
    option.disabled = true;
    if (option.textContent === answer.name) option.classList.add("right");
  }
  if (!right) button.classList.add("wrong");
  byId("quiz-figure").firstChild.classList.remove("hide-flags");   // the issue appears in red

  const feedback = byId("quiz-feedback");
  feedback.dataset.tone = right ? "ok" : "flag";
  byId("feedback-title").textContent = right ? `Right: ${answer.name}` : `Not quite: it's ${answer.name}`;
  byId("feedback-text").textContent = `${answer.explanation} The problem is now marked in red.`;
  byId("feedback-check").replaceChildren(element("strong", "", "On a real chart, check: "), answer.check);
  byId("next-button").textContent = round + 1 < ROUNDS ? "Next chart" : "See my score";
  byId("quiz-score").textContent = `${score} correct`;
  feedback.hidden = false;
  byId("next-button").focus({ preventScroll: true });
  feedback.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function finish() {
  byId("quiz-bar").style.setProperty("--done", "100%");
  byId("quiz-play").hidden = true;
  byId("quiz-end").hidden = false;
  byId("end-score").textContent = `${score} / ${ROUNDS}`;
  const [title, text] = score === ROUNDS
    ? ["A sharp eye!", "You spotted every trick. Now see whether the models can keep up with you."]
    : score >= ROUNDS * 0.6
      ? ["Well spotted", "Most tricks did not fool you. The ones that did are exactly what Chart Check looks for."]
      : ["These tricks work", "That is why they are used. Chart Check can give you a second opinion on real charts."];
  byId("end-title").textContent = title;
  byId("end-text").textContent = text;
  byId("end-title").focus({ preventScroll: true });
}

byId("next-button").addEventListener("click", () => {
  round++;
  if (round < ROUNDS) show();
  else finish();
});
byId("again-button").addEventListener("click", start);
start();

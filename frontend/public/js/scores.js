// Reading the scores in plain words, and what such scores meant on our test charts.
// Pure functions: used by the main page, How it works and the tests.

const THRESHOLD = 0.5;

// The overall ("is it misleading?") score is shown only in words, in five levels.
// from/to: the model's estimate (a probability, calibrated on validation charts)
// that gives this verdict. The decision stays at 0.5. tone drives the colours.
// The edges match the bands of evidence.js, so How it works can say how often
// each verdict was right on the test charts.
const VERDICT_LEVELS = [
  { from: 0.9, to: 1, title: "Very likely misleading", tone: "flag" },
  { from: 0.7, to: 0.9, title: "Likely misleading", tone: "flag" },
  { from: THRESHOLD, to: 0.7, title: "Possibly misleading", tone: "warn" },
  { from: 0.1, to: THRESHOLD, title: "Likely not misleading", tone: "calm" },
  { from: 0, to: 0.1, title: "Very likely not misleading", tone: "ok" },
];

function verdictFor(score) {
  return VERDICT_LEVELS.find((level) => score >= level.from) ?? VERDICT_LEVELS.at(-1);
}

// "90–100%": the estimates that give a verdict.
function levelRange(level) {
  return `${Math.round(level.from * 100)}–${Math.round(level.to * 100)}%`;
}

// A category score in words.
function strengthFor(score) {
  if (score >= 0.9) return { word: "Strong", level: 3 };
  if (score >= 0.7) return { word: "Moderate", level: 2 };
  if (score >= THRESHOLD) return { word: "Weak", level: 1 };
  if (score >= 0.3) return { word: "Faint", level: 0 };
  return { word: "Very faint", level: 0 };
}

// A category score as a percentage: the model's estimate that the issue is in
// the chart. Never shown as certainty. This formats only the text; API values
// and thresholds are unchanged.
function formatPercent(score) {
  if (score > 0.99) return ">99%";
  if (score < 0.01) return "<1%";
  // Just under the 0.5 threshold must not read as 50%: the issue is not flagged.
  if (score < THRESHOLD && Math.round(score * 100) >= 50) return "<50%";
  return `${Math.round(score * 100)}%`;
}

function inBand(band, score) {
  return score >= band.from && (band.to >= 1 ? score <= 1 : score < band.to);
}

// The test charts that got the same verdict as this score:
// { from, to, title, charts, misleading }, summed over the bands of evidence.js.
function binaryEvidence(model, score) {
  const bands = (typeof EVIDENCE !== "undefined" && EVIDENCE.models[model]?.binary) || [];
  const level = verdictFor(score);
  const inside = bands.filter((band) => band.from >= level.from - 1e-9 && band.to <= level.to + 1e-9);
  if (!inside.length) return null;
  return { from: level.from, to: level.to, title: level.title,
    charts: inside.reduce((sum, band) => sum + band.charts, 0),
    misleading: inside.reduce((sum, band) => sum + band.misleading, 0) };
}

function percent(part, whole) {
  return whole ? Math.round((100 * part) / whole) : 0;
}

// A score of 0.5 or more means "misleading", below 0.5 "not misleading": every
// band lies on one side, so the model's answer was right for one part of the bar.
function binaryAnswer(band) {
  const saysMisleading = band.from >= 0.5;
  return { says: saysMisleading ? "misleading" : "not misleading",
    right: saysMisleading ? band.misleading : band.charts - band.misleading };
}

// "Of our 500 test charts, 270 got “Very likely misleading” from this model (an estimate of 90–100%). ..."
function binaryEvidenceLead(band) {
  const total = typeof EVIDENCE !== "undefined" ? EVIDENCE.charts : 500;
  return `Of our ${total} test charts, ${band.charts} got “${band.title}” from this model ` +
    `(an estimate of ${levelRange(band)}). This is how the experts labelled them:`;
}

// "When this model says “Very likely misleading”, it was right for 267 of these 270 charts (99%)."
function binaryEvidenceText(band) {
  const { right } = binaryAnswer(band);
  return `When this model says “${band.title}”, it was right for ${right} of these ` +
    `${band.charts} charts (${percent(right, band.charts)}%).`;
}

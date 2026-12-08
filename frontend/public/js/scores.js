// Reading the scores in plain words, and what such scores meant on our test charts.
// Pure functions: used by the main page, How it works and the tests.

const THRESHOLD = 0.5;

// The overall ("is it misleading?") score in words. tone drives the colours.
function verdictFor(score) {
  if (score >= 0.9) return { title: "Very likely misleading", tone: "flag", word: "very strong signal" };
  if (score >= 0.7) return { title: "Likely misleading", tone: "flag", word: "strong signal" };
  if (score >= THRESHOLD) return { title: "Possibly misleading", tone: "warn", word: "weak signal" };
  if (score >= 0.3) return { title: "Borderline, probably not misleading", tone: "calm", word: "borderline" };
  return { title: "Probably not misleading", tone: "ok", word: "no clear signal" };
}

// A category score in words.
function strengthFor(score) {
  if (score >= 0.9) return { word: "Strong", level: 3 };
  if (score >= 0.7) return { word: "Moderate", level: 2 };
  if (score >= THRESHOLD) return { word: "Weak", level: 1 };
  if (score >= 0.3) return { word: "Faint", level: 0 };
  return { word: "Very faint", level: 0 };
}

// Scores are estimates: never shown as certainty, nor with false precision.
// This formats only the text; API values and thresholds are unchanged.
function formatModelScore(score) {
  if (score > 0.99) return ">0.99";
  if (score < 0.01) return "<0.01";
  if (score >= 0.495 && score < 0.5) return "<0.50";
  return score.toFixed(2);
}

function inBand(band, score) {
  return score >= band.from && (band.to >= 1 ? score <= 1 : score < band.to);
}

// The test charts whose overall score fell in the same band: { from, to, charts, misleading }.
function binaryEvidence(model, score) {
  const bands = (typeof EVIDENCE !== "undefined" && EVIDENCE.models[model]?.binary) || [];
  return bands.find((band) => inBand(band, score)) ?? null;
}

// The categories shown with a score in the same band: { from, to, flags, right }.
function categoryEvidence(model, score) {
  const bands = (typeof EVIDENCE !== "undefined" && EVIDENCE.models[model]?.categories) || [];
  return bands.find((band) => inBand(band, score)) ?? null;
}

function percent(part, whole) {
  return whole ? Math.round((100 * part) / whole) : 0;
}

function bandText(band) {
  return `${band.from.toFixed(1)} and ${band.to.toFixed(1)}`;
}

// "On our 500 test charts, 270 got a score between 0.9 and 1.0 from this model: 267 of them (99%) were misleading."
function binaryEvidenceText(band) {
  const total = typeof EVIDENCE !== "undefined" ? EVIDENCE.charts : 500;
  return `On our ${total} test charts, this model gave ${band.charts} a score between ${bandText(band)}. ` +
    `${band.misleading} of them (${percent(band.misleading, band.charts)}%) really were misleading.`;
}

function categoryEvidenceText(band) {
  return `When this model named an issue with a score between ${bandText(band)} on our test charts, ` +
    `it was right ${band.right} times out of ${band.flags} (${percent(band.right, band.flags)}%).`;
}

// Small building blocks shared by the pages: gauge, bars, elements.
// They need scores.js (formatModelScore, percent).

// Runs fn after the browser has drawn the page, so CSS transitions start from zero.
function nextFrame(fn) {
  if (typeof requestAnimationFrame === "function") requestAnimationFrame(() => requestAnimationFrame(fn));
  else fn();
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// A bar split in two: part of the whole, labelled.
function createShareBar(part, whole, partLabel, restLabel) {
  const wrap = element("div", "share");
  const bar = element("div", "share-bar");
  const fill = element("span", "share-fill");
  bar.setAttribute("role", "img");
  bar.setAttribute("aria-label", `${part} ${partLabel}, ${whole - part} ${restLabel}`);
  fill.style.setProperty("--share", "0%");
  bar.append(fill);
  const legend = element("p", "share-legend");
  const key = (className, count, label) => {
    const item = element("span", `key ${className}`);
    item.append(element("strong", "", String(count)), ` ${label}`);
    return item;
  };
  legend.append(key("part", part, partLabel), key("rest", whole - part, restLabel));
  wrap.append(bar, legend);
  nextFrame(() => fill.style.setProperty("--share", `${percent(part, whole)}%`));
  return wrap;
}

// "How often is a score like this right?": the test charts that got a score in
// the same band, split by the experts' answer, then how often the model was right.
function createBinaryEvidence(band, title) {
  return [
    element("p", "evidence-title", title),
    element("p", "evidence-lead", binaryEvidenceLead(band)),
    createShareBar(band.misleading, band.charts, "misleading", "not misleading"),
    element("p", "evidence-result", binaryEvidenceText(band)),
  ];
}

// A half-circle gauge from 0 to 1 with the 0.5 threshold marked at the top.
function createGauge(score, tone, small = false) {
  const box = element("div", small ? "gauge small" : "gauge");
  box.dataset.tone = tone;
  box.setAttribute("role", "img");
  box.setAttribute("aria-label", `Overall score ${formatModelScore(score)} out of 1; the threshold is 0.5`);
  box.innerHTML =
    '<svg viewBox="0 0 120 80" focusable="false">' +
    '<path class="gauge-track" d="M12 62A48 48 0 0 1 108 62" pathLength="100"/>' +
    '<path class="gauge-value" d="M12 62A48 48 0 0 1 108 62" pathLength="100"/>' +
    '<path class="gauge-tick" d="M60 6V20"/>' +
    '<text class="gauge-number" x="60" y="58"></text>' +
    '<text class="gauge-end" x="12" y="79">0</text><text class="gauge-end" x="108" y="79">1</text>' +
    "</svg>";
  const number = box.querySelector(".gauge-number");
  number.textContent = formatModelScore(score);
  if (number.textContent.length > 4) number.classList.add("long");
  const value = box.querySelector(".gauge-value");
  value.style.setProperty("--offset", "100");
  nextFrame(() => value.style.setProperty("--offset", String(100 - Math.round(score * 100))));
  return box;
}

// A horizontal bar for one score.
function createMeter(score) {
  const meter = element("span", "meter");
  const fill = element("span", "meter-fill");
  meter.setAttribute("aria-hidden", "true");
  fill.style.setProperty("--value", "0%");
  meter.append(fill);
  nextFrame(() => fill.style.setProperty("--value", `${Math.round(score * 100)}%`));
  return meter;
}

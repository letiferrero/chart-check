// Spot the issue (public/js/spot.js): how a game is drawn, the running tally,
// going back to answered charts, and the final summary.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

function element(tag = 'div') {
  const node = { tag, hidden: false, disabled: false, dataset: {}, textContent: '', children: [],
    className: '', href: '', src: '', type: '', attributes: {}, listeners: {},
    style: { properties: {}, setProperty(name, value) { this.properties[name] = value; } },
    classList: { names: new Set(), add(n) { this.names.add(n); },
      remove(n) { this.names.delete(n); }, contains(n) { return this.names.has(n); } },
    addEventListener(type, fn) { this.listeners[type] = fn; },
    click() { this.listeners.click?.(); },
    setAttribute(name, value) { this.attributes[name] = String(value); },
    replaceChildren(...children) { this.children = children; },
    append(...children) { this.children.push(...children); },
    focus() {}, scrollIntoView() {} };
  return node;
}
const text = (node) => typeof node === 'string' ? node
  : node.textContent + node.children.map(text).join('');

const LABELS = ['3d', 'dual axis', 'misrepresentation', 'truncated axis', 'inverted axis'];
function quiz(pool) {
  const elements = new Map();
  const getElementById = (id) => {
    if (!elements.has(id)) elements.set(id, element());
    return elements.get(id);
  };
  const scope = vm.createContext({ console, Math,
    document: { getElementById, createElement: (tag) => element(tag) },
    fetch: () => new Promise(() => {}),
    CATEGORIES: LABELS.map((label) => ({ label, name: label.toUpperCase(), explanation: 'E', check: 'C' })),
    createDrawing: () => element(),
  });
  vm.runInContext(`
    function findCategory(label) { return CATEGORIES.find((c) => c.label === label); }
    function categorySlug(c) { return c.label.replace(/[^a-z0-9]+/g, '-'); }`, scope);
  for (const name of ['scores.js', 'ui.js', 'spot.js']) {
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../public/js', name), 'utf8'), scope);
  }
  scope.__pool = pool;
  vm.runInContext('pool = __pool; start();', scope);
  const state = () => vm.runInContext('({ rounds, round })', scope);
  const answer = (pick) => {   // pick(options, right) -> the text to click
    const { rounds, round } = state();
    const item = rounds[round];
    const right = vm.runInContext('rightText', scope)(item.chart);
    const choice = pick(item.options, right);
    getElementById('quiz-options').children.find((b) => b.dataset.answer === choice).click();
  };
  return { get: getElementById, state, answer };
}

function chart(id, label, modelScore) {
  return { id, file: `charts/${id}.png`, labels: label ? [label] : [], source: 'https://example.org',
    model: { score: modelScore, category: label ?? '3d' } };
}
function bigPool() {
  const pool = [];
  for (let i = 0; i < 40; i++) pool.push(chart(`m${i}`, LABELS[i % LABELS.length], 0.9));
  for (let i = 0; i < 10; i++) pool.push(chart(`f${i}`, null, 0.1));
  return pool;
}

test('a game has five different charts, one or two of them drawn fairly', () => {
  for (let k = 0; k < 30; k++) {
    const q = quiz(bigPool());
    const charts = q.state().rounds.map((r) => r.chart);
    assert.equal(charts.length, 5);
    assert.equal(new Set(charts.map((c) => c.id)).size, 5);
    const fair = charts.filter((c) => !c.labels.length).length;
    assert.ok(fair === 1 || fair === 2, `fair charts: ${fair}`);
    for (const r of q.state().rounds) assert.equal(r.options.length, 4);
  }
});

test('New charts leaves out the previous game when the pool is big enough', () => {
  const q = quiz(bigPool());
  const first = new Set(q.state().rounds.map((r) => r.chart.id));
  q.get('again-button').click();
  const second = q.state().rounds.map((r) => r.chart.id);
  assert.equal(second.filter((id) => first.has(id)).length, 0);
});

test('charts with an issue do not come back while unseen ones are left', () => {
  for (let k = 0; k < 20; k++) {
    const q = quiz(bigPool());
    // Eight games show at most 8 × 4 = 32 of the 40 charts with an issue: none may repeat.
    const flawed = q.state().rounds.map((r) => r.chart.id).filter((id) => id.startsWith('m'));
    let previous = new Set(q.state().rounds.map((r) => r.chart.id));
    for (let game = 2; game <= 10; game++) {
      q.get('again-button').click();
      const ids = q.state().rounds.map((r) => r.chart.id);
      if (game <= 8) flawed.push(...ids.filter((id) => id.startsWith('m')));
      // Never a chart from the game just played.
      assert.equal(ids.filter((id) => previous.has(id)).length, 0);
      previous = new Set(ids);
    }
    assert.equal(new Set(flawed).size, flawed.length);
  }
});

test('a small pool still gives a full game', () => {
  const pool = [chart('a', '3d', 0.9), chart('b', 'dual axis', 0.9), chart('c', null, 0.1),
    chart('d', 'misrepresentation', 0.9), chart('e', 'truncated axis', 0.9), chart('f', '3d', 0.9),
    chart('g', 'inverted axis', 0.9), chart('h', null, 0.1), chart('i', 'dual axis', 0.9)];
  const q = quiz(pool);
  q.get('again-button').click();
  assert.equal(q.state().rounds.length, 5);
});

test('the tally counts right answers for you and the model, labelled', () => {
  // The model misses every misleading chart in this pool.
  const pool = bigPool().map((c) => ({ ...c, model: { ...c.model, score: c.labels.length ? 0.2 : 0.1 } }));
  const q = quiz(pool);
  assert.equal(q.get('tally-you').textContent, '0');
  q.answer((options, right) => right);
  const fairFirst = !q.state().rounds[0].chart.labels.length;
  assert.equal(q.get('tally-you').textContent, '1');
  assert.equal(q.get('tally-model').textContent, fairFirst ? '1' : '0');
  assert.match(q.get('quiz-tally').attributes['aria-label'], /you 1, the model \d, out of 1/);
});

test('Next appears only after answering; Previous shows the stored answer again', () => {
  const q = quiz(bigPool());
  assert.equal(q.get('prev-button').hidden, true);
  assert.equal(q.get('next-button').hidden, true);
  let wrongChoice;
  q.answer((options, right) => (wrongChoice = options.find((o) => o !== right)));
  assert.equal(q.get('next-button').hidden, false);
  assert.equal(q.get('quiz-feedback').hidden, false);
  q.get('next-button').click();
  assert.equal(q.state().round, 1);
  assert.equal(q.get('quiz-feedback').hidden, true);
  assert.equal(q.get('next-button').hidden, true);
  assert.equal(q.get('prev-button').hidden, false);

  q.get('prev-button').click();
  assert.equal(q.state().round, 0);
  assert.equal(q.get('quiz-feedback').hidden, false);
  const buttons = q.get('quiz-options').children;
  assert.ok(buttons.every((b) => b.disabled));
  const wrong = buttons.find((b) => b.dataset.answer === wrongChoice);
  assert.ok(wrong.classList.contains('wrong'));
  assert.ok(!wrong.classList.contains('just'), 'no shake when looking back');
  assert.equal(q.get('tally-you').textContent, '0');
  buttons.find((b) => b !== wrong).click();
  assert.equal(q.get('tally-you').textContent, '0', 'an answer cannot be changed');
});

test('the final score compares you with the model and lists the issues of this game only', () => {
  const q = quiz(bigPool());
  for (let i = 0; i < 5; i++) {
    q.answer((options, right) => (i < 3 ? right : options.find((o) => o !== right)));
    q.get('next-button').click();
  }
  assert.equal(q.get('quiz-end').hidden, false);
  assert.equal(q.get('end-you').textContent, '3 / 5');
  assert.equal(q.get('end-model').textContent, '5 / 5');
  assert.equal(q.get('end-title').textContent, 'The model wins');

  const spotted = q.get('end-spotted-list').children.map(text).join(' | ');
  const missed = q.get('end-missed-list').children.map(text);
  assert.equal(missed.length, 2);
  for (const line of missed) assert.match(line, / · you said: /);
  // Each line starts with the issue's name; only issues of this game are named there.
  const named = [...q.get('end-spotted-list').children, ...q.get('end-missed-list').children]
    .map((li) => text(li.children[0]));
  const inGame = new Set(q.state().rounds.map((r) => r.chart.labels[0]?.toUpperCase() ?? 'Drawn fairly'));
  for (const name of named) assert.ok(inGame.has(name), `${name} was not in this game`);
  assert.ok(spotted.length > 0);
  const endText = q.get('end-text').textContent;
  assert.match(endText, /the model gets about 100% of these charts right: to beat it, you need about 10 right answers in 10/);
  assert.doesNotMatch(endText, /fair to you|handles well/);

  q.get('review-button').click();
  assert.equal(q.get('quiz-play').hidden, false);
  assert.equal(q.state().round, 4);
  assert.equal(q.get('next-button').textContent, 'See my score');
});

test('a fair chart counts as "Drawn fairly" in the summary', () => {
  const q = quiz(bigPool());
  for (let i = 0; i < 8; i++) { q.answer((options, right) => right); q.get('next-button').click(); }
  assert.equal(q.get('end-title').textContent, 'A draw with the model');
  assert.equal(q.get('end-missed').hidden, true);
  assert.match(q.get('end-spotted-list').children.map(text).join(' '), /Drawn fairly/);
});

test('the feedback explains the chart itself when it has a note', () => {
  const pool = bigPool().map((c) => ({ ...c, note: `About ${c.id}` }));
  const q = quiz(pool);
  q.answer((options, right) => right);
  const id = q.state().rounds[0].chart.id;
  assert.equal(q.get('feedback-text').textContent, `About ${id}`);
});

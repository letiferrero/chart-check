const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const context = vm.createContext({});
vm.runInContext(fs.readFileSync(path.join(__dirname, '../public/js/quality.js'), 'utf8'), context);
const assess = (...args) => context.assessImageQuality(...args);

function chart(w, h) {
  const data = new Uint8ClampedArray(w * h * 4).fill(255);
  for (let y = 40; y < h - 40; y++) {
    for (let x = 40; x < w - 40; x++) {
      if ((x % 60 < 25 && y > h / 3) || y % 80 < 2) {
        const i = (y * w + x) * 4;
        data[i] = data[i + 1] = data[i + 2] = 0;
      }
    }
  }
  return data;
}
function blur(data, w, h) {
  // Repeated separable box blur creates a known blurred version of the fixture.
  for (let pass = 0; pass < 4; pass++) {
    for (const axis of [1, w]) {
      const output = new Uint8ClampedArray(data);
      for (let y = 4; y < h - 4; y++) for (let x = 4; x < w - 4; x++) {
        const i = y * w + x;
        let total = 0;
        for (let d = -4; d <= 4; d++) total += data[(i + d * axis) * 4];
        output[i * 4] = output[i * 4 + 1] = output[i * 4 + 2] = total / 9;
      }
      data = output;
    }
  }
  return data;
}

const panel = (p, name) => p.panels.find((item) => item.dataset.panel === name);

test('low resolution is not clear, and the message gives the minimum size', () => {
  const result = assess(200, 150, chart(200,150),200,150);
  assert.equal(result.isClear, false);
  assert.match(result.issues.join(' '), /200 × 150 pixels/);
  assert.match(result.issues.join(' '), /at least 320 pixels on its longer side and 160 pixels on its shorter side/);
});
test('clear chart is not flagged just because it has white background', () => {
  assert.equal(assess(600,400,chart(600,400),600,400).isClear, true);
});
test('known heavily blurred chart is not clear, and its pixels are unchanged', () => {
  const data = blur(chart(600,400),600,400), original = new Uint8ClampedArray(data);
  const result = assess(600,400,data,600,400);
  assert.equal(result.isClear,false,JSON.stringify(result));
  assert.match(result.issues.join(' '), /blurred/);
  assert.deepEqual(data,original);
});
test('lack of edges alone is not treated as proof of blur', () => {
  const data = new Uint8ClampedArray(600*400*4).fill(255);
  const result = assess(600,400,data,600,400);
  assert.equal(result.blurRatio,null);
  assert.equal(result.isClear,true);
});
test('fully transparent background is measured as white', () => {
  const data = new Uint8ClampedArray(600*400*4);
  assert.equal(assess(600,400,data,600,400).isClear,true);
});
test('unmeasurable pixels still check the resolution', () => {
  assert.equal(assess(600,400,null,0,0).isClear,true);
  assert.equal(assess(200,150,null,0,0).isClear,false);
});

function page({ clear = true, notChart = null } = {}) {
  const elements = new Map(), panels = ['empty','ready','quality','checking','loading','results','error'].map(name => ({ dataset:{panel:name}, hidden:true }));
  function element() { return { hidden:false, disabled:false, value:'', listeners:{},
    classList:{toggle(){}}, addEventListener(name,fn){this.listeners[name]=fn;},
    replaceChildren(){}, append(){}, focus(){}, scrollIntoView(){}, removeAttribute(){}, click(){} }; }
  const document = { body:{dataset:{}}, getElementById(id){if(!elements.has(id))elements.set(id,element());return elements.get(id);},
    querySelector(){return element();}, querySelectorAll(){return panels;}, createElement:element };
  const calls = [], steps = [];
  const scope = vm.createContext({ document, AbortController, console,
    URL:{createObjectURL:()=> 'blob:test',revokeObjectURL(){}},
    window:{matchMedia:()=>({matches:false}),addEventListener(){}},
    CONFIG:{MAX_FILE_BYTES:10_000_000,USE_MOCK:true}, CATEGORIES:[],
    QUALITY_POLICY:context.QUALITY_POLICY ?? {minLongSide:320,minShortSide:160},
    fetchModels:async()=>({names:[]}),
    inspectImageQuality:async()=>{steps.push('quality');return clear?{isClear:true,issues:[]}:{isClear:false,issues:['Potential blur']};},
    checkChart:async()=>{steps.push('chart');return notChart;},
    analyzeChart:async(file)=>{steps.push('analyze');calls.push(file);return {};},
  });
  for (const name of ['ui.js','app.js']) vm.runInContext(fs.readFileSync(path.join(__dirname,'../public/js',name),'utf8'),scope);
  scope.showResults=()=>{};
  scope.showNotChart=()=>{steps.push('not-chart');panels.forEach(item=>{item.hidden=item.dataset.panel!=='results';});};
  const file={name:'chart.png',size:80,slice:()=>({arrayBuffer:async()=>Uint8Array.from([0x89,0x50,0x4e,0x47,0x0d,0x0a,0x1a,0x0a]).buffer})};
  return {scope,elements,panels,calls,steps,file};
}

test('a blurred image stops at step 1: no chart check, no analysis, only check another chart',async()=>{
  const p=page({clear:false});
  await p.scope.selectFiles([p.file]);
  assert.equal(panel(p,'quality').hidden,false);
  assert.deepEqual(p.steps,['quality']);
  await p.scope.analyze();
  assert.equal(p.calls.length,0);
  p.elements.get('quality-another-button').listeners.click();
  assert.equal(panel(p,'empty').hidden,false);
});
test('a clear image that is not a chart stops at step 2',async()=>{
  const p=page({notChart:{notChart:true}});
  await p.scope.selectFiles([p.file]);
  assert.deepEqual(p.steps,['quality','chart','not-chart']);
  await p.scope.analyze();
  assert.equal(p.calls.length,0);
});
test('a clear chart is analyzed after both checks, with the original file',async()=>{
  const p=page();
  await p.scope.selectFiles([p.file]);
  assert.equal(panel(p,'ready').hidden,false);
  await p.scope.analyze();
  assert.deepEqual(p.steps,['quality','chart','analyze']);
  assert.equal(p.calls[0],p.file);
});
test('removing the image during the chart check drops its answer',async()=>{
  const p=page();
  let answer;
  p.scope.checkChart=()=>new Promise(resolve=>{answer=resolve;});
  const pending=p.scope.selectFiles([p.file]);
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(panel(p,'checking').hidden,false);
  p.scope.reset();
  answer(null);
  await pending;
  assert.equal(panel(p,'empty').hidden,false);
  await p.scope.analyze();
  assert.equal(p.calls.length,0);
});

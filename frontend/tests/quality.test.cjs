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

test('low resolution warns, regardless of high contrast', () => {
  assert.equal(assess(200, 150, chart(200,150),200,150).needsConfirmation, true);
});
test('clear chart is not flagged just because it has white background', () => {
  assert.equal(assess(600,400,chart(600,400),600,400).needsConfirmation, false);
});
test('known heavily blurred chart warns without changing its pixels', () => {
  const data = blur(chart(600,400),600,400), original = new Uint8ClampedArray(data);
  const result = assess(600,400,data,600,400);
  assert.equal(result.needsConfirmation,true,JSON.stringify(result));
  assert.match(result.issues.join(' '), /blurred/);
  assert.deepEqual(data,original);
});
test('lack of edges alone is not treated as proof of blur', () => {
  const data = new Uint8ClampedArray(600*400*4).fill(255);
  const result = assess(600,400,data,600,400);
  assert.equal(result.blurRatio,null);
  assert.equal(result.needsConfirmation,false);
});
test('fully transparent background is measured as white', () => {
  const data = new Uint8ClampedArray(600*400*4);
  assert.equal(assess(600,400,data,600,400).needsConfirmation,false);
});

function page() {
  const elements = new Map(), panels = ['empty','ready','quality','loading','results','error'].map(name => ({ dataset:{panel:name}, hidden:true }));
  function element() { return { hidden:false, disabled:false, value:'', listeners:{},
    classList:{toggle(){}}, addEventListener(name,fn){this.listeners[name]=fn;},
    replaceChildren(){}, append(){}, focus(){}, scrollIntoView(){}, removeAttribute(){}, click(){} }; }
  const document = { getElementById(id){if(!elements.has(id))elements.set(id,element());return elements.get(id);},
    querySelector(){return element();}, querySelectorAll(){return panels;}, createElement:element };
  const calls = [];
  const scope = vm.createContext({ document, AbortController, console,
    URL:{createObjectURL:()=> 'blob:test',revokeObjectURL(){}},
    window:{matchMedia:()=>({matches:false}),addEventListener(){}},
    CONFIG:{MAX_FILE_BYTES:10_000_000,USE_MOCK:true}, CATEGORIES:[],
    fetchModels:async()=>({names:[]}),
    inspectImageQuality:async()=>({needsConfirmation:true,issues:['Potential blur']}),
    analyzeChart:async(file)=>{calls.push(file);return {};},
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname,'../public/js/app.js'),'utf8'),scope);
  scope.showResults=()=>{};
  const file={name:'chart.png',size:80,slice:()=>({arrayBuffer:async()=>Uint8Array.from([0x89,0x50,0x4e,0x47,0x0d,0x0a,0x1a,0x0a]).buffer})};
  return {scope,elements,panels,calls,file};
}

test('no upload before confirmation, original file sent on continue, warning retained',async()=>{
  const p=page();
  await p.scope.selectFiles([p.file]);
  await p.scope.analyze();
  assert.equal(p.calls.length,0);
  assert.equal(p.panels.find(panel=>panel.dataset.panel==='quality').hidden,false);
  p.elements.get('quality-continue-button').listeners.click();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(p.calls.length,1);
  assert.equal(p.calls[0],p.file);
  assert.equal(p.elements.get('quality-notice').hidden,false);
});
test('replacing a warned file requires a new confirmation; reset clears warning',async()=>{
  const p=page();
  await p.scope.selectFiles([p.file]);
  p.elements.get('quality-continue-button').listeners.click();
  await new Promise(resolve=>setImmediate(resolve));
  const next={...p.file,name:'another.png'};
  await p.scope.selectFiles([next]);
  await p.scope.analyze();
  assert.equal(p.calls.length,1);
  assert.equal(p.panels.find(panel=>panel.dataset.panel==='quality').hidden,false);
  p.scope.reset();
  assert.equal(p.elements.get('quality-notice').hidden,true);
  await p.scope.analyze();
  assert.equal(p.calls.length,1);
});
test('going back does not approve uploading, clear image needs no confirmation',async()=>{
  const p=page();
  await p.scope.selectFiles([p.file]);
  await p.scope.analyze();
  p.elements.get('quality-back-button').listeners.click();
  await p.scope.analyze();
  assert.equal(p.calls.length,0);
  p.scope.inspectImageQuality=async()=>({needsConfirmation:false,issues:[]});
  await p.scope.selectFiles([{...p.file,name:'clear.png'}]);
  await p.scope.analyze();
  assert.equal(p.calls.length,1);
});

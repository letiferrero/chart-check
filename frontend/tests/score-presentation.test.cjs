const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
function element() {
  const node = { hidden:false, disabled:false, dataset:{}, value:'', open:false, textContent:'', children:[],
    className:'', innerHTML:'', title:'', href:'', attributes:{},
    style:{ properties:{}, setProperty(name, value){ this.properties[name]=value; } },
    classList:{ names:new Set(), add(n){this.names.add(n);}, remove(n){this.names.delete(n);},
      contains(n){return this.names.has(n);}, toggle(n, force){ const on = force ?? !this.names.has(n);
        if (on) this.names.add(n); else this.names.delete(n); return on; } },
    addEventListener(){}, setAttribute(name, value){ this.attributes[name]=String(value); },
    removeAttribute(name){ delete this.attributes[name]; },
    replaceChildren(...children){ this.children=children; }, append(...children){ this.children.push(...children); },
    querySelector(){ return element(); }, focus(){}, scrollIntoView(){} };
  Object.defineProperty(node, 'firstChild', { get(){ return node.children[0]; } });
  return node;
}
function page() {
  const elements = new Map();
  const categories=['3d','discretized continuous variable','dual axis','inappropriate axis range',
    'inappropriate item order','inappropriate use of line chart','inappropriate use of pie chart',
    'inconsistent binning size','inconsistent tick intervals','inverted axis','misrepresentation','truncated axis']
    .map(name=>({id:name,label:name,name,check:'Check the chart',explanation:'What it is'}));
  const scope=vm.createContext({console, AbortController, URLSearchParams,
    document:{body:element(),getElementById(id){if(!elements.has(id))elements.set(id,element());return elements.get(id);},
      querySelector:element,querySelectorAll:()=>[],createElement:element},
    window:{matchMedia:()=>({matches:false}),addEventListener(){}},
    CONFIG:{MAX_FILE_BYTES:10_000_000,USE_MOCK:true}, CATEGORIES:[],
    fetchModels:async()=>({names:[]}),createDrawing:element,
    categorySlug:category=>category.label.replace(/ /g,'-'),
    findCategory:name=>categories.find(c=>c.id===name),
  });
  for(const name of ['evidence.js','scores.js','ui.js','api.js','quality.js','app.js'])vm.runInContext(fs.readFileSync(path.join(__dirname,'../public/js',name),'utf8'),scope);
  const scores=categories.map(category=>({category,score:0.1}));
  const base={modelVersion:'siglip_sequential_10k_real_binary',isMock:false,scores,warnings:[],disclaimer:'Experimental',
    isMisleading:true,binaryScore:0.9,topCategories:[],conditionalCategories:true};
  return {scope,elements,base,categories};
}
test('category percentages never round a high response to certainty',()=>{
  const p=page();
  const f=p.scope.formatPercent;
  assert.equal(f(0.9996676445),'>99%');
  assert.equal(f(1),'>99%');
  assert.equal(f(0.995),'>99%');
  assert.equal(f(0.99),'99%');
  assert.equal(f(0.823),'82%');
  assert.equal(f(0.5),'50%');
  assert.equal(f(0.49999),'<50%');
  assert.equal(f(0.496),'<50%');
  assert.equal(f(0.494),'49%');
  assert.equal(f(0),'<1%');
});
test('negative binary hides all assignments; preserves raw scores only in closed details',()=>{
  const p=page();
  p.base.scores[0].score=0.7;
  p.base.warnings=[{...p.base.scores[0],explanation:'Legacy ungated warning'}];
  p.base.topCategories=[p.base.scores[0]];
  p.scope.showResults({...p.base,isMisleading:false,binaryScore:0.1});
  assert.equal(p.elements.get('issues').children.length,0);
  assert.equal(p.elements.get('top-categories').hidden,true);
  assert.equal(p.elements.get('category-scores-panel').hidden,true);
  assert.equal(p.elements.get('inactive-category-scores').hidden,false);
  assert.equal(p.elements.get('inactive-category-scores').open,false);
  assert.equal(p.elements.get('inactive-score-list').children.length,12);
  assert.match(p.elements.get('inactive-score-explanation').textContent,/not applied/);
});
test('two thresholded categories both appear in the summary and cards',()=>{
  const p=page();
  p.base.warnings=[{category:p.categories[10],score:0.8,explanation:'A'},
                   {category:p.categories[11],score:0.6,explanation:'B'}];
  p.base.topCategories=p.base.scores.slice(0,2);
  p.scope.showResults(p.base);
  assert.equal(p.elements.get('issues').children.length,2);
  assert.match(p.elements.get('results-summary').textContent,/misrepresentation.*Also possible: truncated axis/);
  assert.equal(p.elements.get('top-categories').hidden,true);
  assert.equal(p.elements.get('inactive-category-scores').hidden,true);
  assert.equal(p.elements.get('category-scores-panel').hidden,false);
});
test('positive binary with no category above threshold is labelled explicitly',()=>{
  const p=page();p.base.topCategories=p.base.scores.slice(0,2);
  p.scope.showResults(p.base);
  assert.match(p.elements.get('results-summary').textContent,/no single category reached/);
  assert.equal(p.elements.get('results-title').textContent,'Very likely misleading');
  assert.equal(p.elements.get('issues').children.length,0);
  assert.equal(p.elements.get('issues-box').hidden,true);
  assert.equal(p.elements.get('top-categories').hidden,false);
});
test('legacy model still displays independent category warnings',()=>{
  const p=page();p.base.warnings=[{category:p.categories[0],score:.8,explanation:'A'}];
  p.scope.showResults({...p.base,isMisleading:null,binaryScore:null,conditionalCategories:false});
  assert.equal(p.elements.get('issues').children.length,1);
  assert.equal(p.elements.get('category-scores-panel').hidden,false);
});
test('independent dual-head model shows both outputs when they disagree',()=>{
  // EfficientNet: binary 0.1 (not misleading), categories still flagged by their own head.
  const p=page();
  const raw={model_version:'efficientnet_b0_keras_synth10k_to_real',is_mock:false,disclaimer:'Experimental',
    issue_scores:p.categories.map(category=>({category:category.id,score:.2})),
    warnings:[{category:p.categories[10].id,score:.9,explanation:'A'},{category:p.categories[11].id,score:.8,explanation:'B'}],
    binary_score:.1,is_misleading:false};
  const parsed=p.scope.parseResponse(raw);
  assert.equal(parsed.conditionalCategories,false);
  assert.equal(parsed.isMisleading,false);
  assert.equal(parsed.binaryScore,.1);
  p.scope.showResults(parsed);
  assert.equal(p.elements.get('issues').children.length,2);
  assert.equal(p.elements.get('category-scores-panel').hidden,false);
  assert.equal(p.elements.get('inactive-category-scores').hidden,true);
  assert.match(p.elements.get('results-summary').textContent,/not misleading.*flagged 2 categories.*independent and can disagree/);
});
test('API parser preserves full numeric precision and conditional metadata',()=>{
  const p=page();
  const raw={model_version:'siglip',is_mock:false,disclaimer:'Experimental',
    issue_scores:p.categories.map(category=>({category:category.id,score:.9996676445})),
    warnings:[],binary_score:.9,is_misleading:true,top_categories:[],category_score_type:'conditional_on_misleading'};
  const parsed=p.scope.parseResponse(raw);
  assert.equal(parsed.scores[0].score,.9996676445);
  assert.equal(parsed.conditionalCategories,true);
});

test('not-a-chart offers "analyze anyway"; a forced result says so',()=>{
  const p=page();
  p.scope.showNotChart({modelVersion:'siglip',isMock:false,chartScore:0.1,message:'Not a chart',disclaimer:'x'});
  assert.equal(p.elements.get('force-button').hidden,false);
  assert.equal(p.elements.get('forced-note').hidden,true);
  p.scope.showResults(p.base);
  assert.equal(p.elements.get('force-button').hidden,true);
  assert.equal(p.elements.get('forced-note').hidden,true);
});
test('the API url asks to skip the chart check only when forced',()=>{
  const p=page();
  p.scope.CONFIG.API_URL='https://api/predict';
  assert.equal(p.scope.predictUrl('',false),'https://api/predict');
  assert.equal(p.scope.predictUrl('siglip',false),'https://api/predict?model=siglip');
  assert.equal(p.scope.predictUrl('siglip',true),'https://api/predict?model=siglip&skip_chart_check=true');
});

test('the overall score is put in five verdicts, with the decision kept at 0.5',()=>{
  const p=page();
  const title=(score)=>p.scope.verdictFor(score).title;
  assert.equal(title(1),'Very likely misleading');
  assert.equal(title(0.9),'Very likely misleading');
  assert.equal(title(0.89),'Likely misleading');
  assert.equal(title(0.7),'Likely misleading');
  assert.equal(title(0.5),'Possibly misleading');
  assert.equal(title(0.4999),'Likely not misleading');
  assert.equal(title(0.1),'Likely not misleading');
  assert.equal(title(0.05),'Very likely not misleading');
  assert.equal(title(0),'Very likely not misleading');
  assert.equal(p.scope.levelRange(p.scope.verdictFor(0.95)),'90–100%');
  assert.equal(p.scope.levelRange(p.scope.verdictFor(0.3)),'10–50%');
  // The API decision wins if it ever differs from the band (never in practice).
  const described=p.scope.describeResult({...p.base,isMisleading:false,binaryScore:0.12});
  assert.equal(described.tone,'calm');
  assert.equal(p.scope.describeResult({...p.base,isMisleading:false,binaryScore:0.05}).tone,'ok');
  assert.equal(p.scope.describeResult({...p.base,isMisleading:false,binaryScore:0.6}).title,'Likely not misleading');
  assert.match(described.summary,/did not flag/);
});
test('a result shows the verdict in words, no number, and points to How it works',()=>{
  const p=page();
  p.scope.showResults({...p.base,binaryScore:0.95});
  assert.equal(p.elements.get('results-title').textContent,'Very likely misleading');
  assert.equal(p.elements.get('verdict-eyebrow').textContent,'Overall verdict');
  assert.equal(p.elements.get('score-note').hidden,false);
  assert.equal(p.elements.get('verdict').dataset.tone,'flag');
  assert.doesNotMatch(p.elements.get('results-summary').textContent,/0\.9|95/);
  p.scope.showNotChart({modelVersion:'siglip',isMock:false,chartScore:0.1,message:'Not a chart',disclaimer:'x'});
  assert.equal(p.elements.get('score-note').hidden,true);
  assert.equal(p.elements.get('issues-box').hidden,true);
});
test('How it works says how often each verdict was right, summed over its bands',()=>{
  const p=page();
  const model='siglip_sequential_10k_real_binary';
  const bands=vm.runInContext('EVIDENCE',p.scope).models[model].binary;
  const top=p.scope.binaryEvidence(model,0.95);
  assert.equal(top.title,'Very likely misleading');
  assert.equal(top.charts,bands.find(b=>b.from===0.9).charts);
  // "Likely not misleading" covers two bands: 0.1-0.3 and 0.3-0.5.
  const low=p.scope.binaryEvidence(model,0.2);
  assert.equal(low.charts,bands.filter(b=>b.from>=0.1&&b.to<=0.5).reduce((n,b)=>n+b.charts,0));
  assert.match(p.scope.binaryEvidenceLead(top),/Of our 500 test charts, \d+ got “Very likely misleading” from this model \(an estimate of 90–100%\)\. This is how the experts labelled them:/);
  assert.match(p.scope.binaryEvidenceText(low),/When this model says “Likely not misleading”, it was right for \d+ of these \d+ charts \(\d+%\)\./);
  assert.equal(p.scope.binaryEvidence('mock-v0.1',0.95),null);
});
test('each flagged category gets a card with its meaning, what to check and a link',()=>{
  const p=page();
  p.base.warnings=[{category:p.categories[11],score:0.8,explanation:'A'}];
  p.scope.showResults(p.base);
  const card=p.elements.get('issues').children[0];
  const texts=JSON.stringify(card.children.map(child=>child.children.map(c=>c?.textContent ?? c)));
  assert.match(texts,/What it means/);
  assert.match(texts,/What to check/);
  assert.equal(card.children.at(-1).href,'how-it-works.html#truncated-axis');
  assert.equal(p.elements.get('issues-box').hidden,false);
  // The percentage only, and no sentence about the test charts.
  assert.equal(card.children[0].children[1].children[1].textContent,'80% likely');
  assert.equal(card.children.length,4);
});
test('issues are listed from the most likely, with percentages',()=>{
  const p=page();
  p.base.warnings=[{category:p.categories[11],score:0.6,explanation:'B'},
                   {category:p.categories[10],score:0.95,explanation:'A'}];
  p.scope.showResults(p.base);
  assert.equal(p.elements.get('results-summary').textContent,
    'Potential issue: misrepresentation (95%). Also possible: truncated axis (60%).');
  assert.equal(p.elements.get('issues').children[0].children[0].children[1].children[0].textContent,'misrepresentation');
});
test('all category scores are listed from the highest',()=>{
  const p=page();
  p.base.scores[3].score=0.4; p.base.scores[7].score=0.3;
  p.scope.showResults(p.base);
  const first=p.elements.get('all-scores').children[0];
  assert.equal(first.children[0].textContent,'inappropriate axis range');
  assert.equal(first.children[2].textContent,'40%');
});
const SIGLIP='siglip_sequential_10k_real_binary', EFFNET='efficientnet_b0_sequential_10k_real', CNN='cnn_from_scratch_real_only';
const answers=(siglip,effnet,cnn)=>[{model:SIGLIP,decision:siglip},{model:EFFNET,decision:effnet},{model:CNN,decision:cnn}];
test('model agreement is explained with the test-chart accuracy',()=>{
  const p=page();
  assert.match(p.scope.agreementText(answers(true,true,true)),/agree on the overall verdict\. .*right 94% of the time \(363 of 500/);
  assert.match(p.scope.agreementText(answers(false,false,false)),/right 94% of the time/);
  assert.match(p.scope.agreementText(answers(true,false,true)),/disagree.*only 74%/);
  assert.match(p.scope.agreementText(answers(true,null,null)),/Not enough/);
});
test('a partial comparison does not get the three-model figures',()=>{
  const p=page();
  const missingCnn=p.scope.agreementText(answers(true,true,null));
  assert.doesNotMatch(missingCnn,/94%|363/);
  assert.match(missingCnn,/2 models that answered agree on the overall verdict\..* cnn_from_scratch_real_only gave no answer/);
  // The default model itself failed.
  const missingSiglip=p.scope.agreementText(answers(null,true,true));
  assert.doesNotMatch(missingSiglip,/94%|default model was right/);
  assert.match(missingSiglip,/siglip_sequential_10k_real_binary gave no answer/);
  assert.doesNotMatch(p.scope.agreementText(answers(null,true,false)),/74%/);
});
test('a "not a chart" answer counts as no answer',()=>{
  const p=page();
  const card={dataset:{},firstChild:{},replaceChildren(){}};
  const decision=p.scope.fillCompareCard(card,{notChart:true});
  assert.equal(decision,null);
  const text=p.scope.agreementText(answers(true,decision,true));
  assert.doesNotMatch(text,/94%/);
  assert.match(text,/efficientnet_b0_sequential_10k_real gave no answer/);
});
test('a site with two models gets no three-model figures',()=>{
  const p=page();
  const two=[{model:SIGLIP,decision:true},{model:EFFNET,decision:true}];
  assert.match(p.scope.agreementText(two),/^The models agree on the overall verdict\./);
  assert.equal(p.scope.agreementText([{model:SIGLIP,decision:true},{model:EFFNET,decision:false}]),'The models disagree on the overall verdict.');
});
test('agreeing on the verdict is not presented as agreeing on the issue',()=>{
  const p=page();
  const same=[{model:SIGLIP,decision:true,issue:'Truncated axis'},{model:EFFNET,decision:true,issue:'Truncated axis'},{model:CNN,decision:true,issue:'Truncated axis'}];
  assert.match(p.scope.agreementText(same),/same top issue, Truncated axis; the figures above are about the verdict only/);
  const different=[{model:SIGLIP,decision:true,issue:'Truncated axis'},{model:EFFNET,decision:true,issue:'Dual axis'},{model:CNN,decision:true,issue:null}];
  assert.match(p.scope.agreementText(different),/do not name the same issue.*does not confirm any of the issues/);
  // Not misleading: no issue sentence at all.
  assert.doesNotMatch(p.scope.agreementText(answers(false,false,false)),/issue/);
});

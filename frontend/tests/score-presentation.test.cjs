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
test('extreme score formatting never rounds a high response to certainty',()=>{
  const p=page();
  assert.equal(p.scope.formatModelScore(0.9996676445),'>0.99');
  assert.equal(p.scope.formatModelScore(1),'>0.99');
  assert.equal(p.scope.formatModelScore(0.995),'>0.99');
  assert.equal(p.scope.formatModelScore(0),'<0.01');
  assert.equal(p.scope.formatModelScore(0.49999),'<0.50');
  assert.equal(p.scope.formatModelScore(0.496),'<0.50');
  assert.equal(p.scope.formatModelScore(0.8),'0.80');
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

test('the overall score is put in words by band, with the decision kept at 0.5',()=>{
  const p=page();
  const title=(score)=>p.scope.verdictFor(score).title;
  assert.equal(title(0.95),'Very likely misleading');
  assert.equal(title(0.75),'Likely misleading');
  assert.equal(title(0.5),'Possibly misleading');
  assert.equal(title(0.42),'Borderline, probably not misleading');
  assert.equal(title(0.05),'Probably not misleading');
  // The API decision wins if it ever differs from the band (never in practice).
  const described=p.scope.describeResult({...p.base,isMisleading:false,binaryScore:0.12});
  assert.equal(described.tone,'ok');
  assert.match(described.summary,/did not flag/);
});
test('a result shows what such a score meant on the test charts',()=>{
  const p=page();
  p.scope.showResults({...p.base,binaryScore:0.95});
  const box=p.elements.get('binary-evidence');
  assert.equal(box.hidden,false);
  const text=box.children.map(child=>child.textContent).join(' ');
  assert.match(text,/Of our 500 test charts, \d+ got a score between 0\.9 and 1\.0 from this model\. This is how the experts labelled them:/);
  assert.match(text,/the model says “misleading”, and it was right for \d+ of these \d+ charts \(\d+%\)/);
  assert.equal(p.elements.get('verdict').dataset.tone,'flag');
  assert.match(p.elements.get('verdict-eyebrow').textContent,/Overall score 0\.95/);
});
test('an unknown model gets no evidence line, but still a verdict',()=>{
  const p=page();
  p.scope.showResults({...p.base,modelVersion:'mock-v0.1'});
  assert.equal(p.elements.get('binary-evidence').hidden,true);
  assert.equal(p.elements.get('results-title').textContent,'Very likely misleading');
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
});
test('all category scores are listed from the highest',()=>{
  const p=page();
  p.base.scores[3].score=0.4; p.base.scores[7].score=0.3;
  p.scope.showResults(p.base);
  const first=p.elements.get('all-scores').children[0].children[0].textContent;
  assert.equal(first,'inappropriate axis range');
});
const SIGLIP='siglip_sequential_10k_real_binary', EFFNET='efficientnet_b0_sequential_10k_real', CNN='cnn_from_scratch_real_only';
const answers=(siglip,effnet,cnn)=>[{model:SIGLIP,decision:siglip},{model:EFFNET,decision:effnet},{model:CNN,decision:cnn}];
test('model agreement is explained with the test-chart accuracy',()=>{
  const p=page();
  assert.match(p.scope.agreementText(answers(true,true,true)),/agree\. .*right 94% of the time \(363 of 500/);
  assert.match(p.scope.agreementText(answers(false,false,false)),/right 94% of the time/);
  assert.match(p.scope.agreementText(answers(true,false,true)),/disagree.*only 74%/);
  assert.match(p.scope.agreementText(answers(true,null,null)),/Not enough/);
});
test('a partial comparison does not get the three-model figures',()=>{
  const p=page();
  const missingCnn=p.scope.agreementText(answers(true,true,null));
  assert.doesNotMatch(missingCnn,/94%|363/);
  assert.match(missingCnn,/2 models that answered agree\. cnn_from_scratch_real_only gave no answer/);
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
  assert.equal(p.scope.agreementText(two),'The models agree.');
  assert.equal(p.scope.agreementText([{model:SIGLIP,decision:true},{model:EFFNET,decision:false}]),'The models disagree.');
});
test('the category evidence counts only categories the site shows',()=>{
  const p=page();
  const band=p.scope.categoryEvidence('siglip_sequential_10k_real_binary',0.95);
  assert.ok(band.flags>0 && band.right<=band.flags);
  assert.equal(p.scope.categoryEvidence('siglip_sequential_10k_real_binary',0.3),null);
});

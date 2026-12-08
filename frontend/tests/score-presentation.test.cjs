const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
function page() {
  const elements = new Map();
  function element() { return { hidden:false, disabled:false, dataset:{}, value:'', open:false, textContent:'', children:[],
    classList:{toggle(){}}, addEventListener(){},
    replaceChildren(...children){this.children=children;}, append(...children){this.children.push(...children);}, focus(){}, scrollIntoView(){} }; }
  const categories=['3d','discretized continuous variable','dual axis','inappropriate axis range',
    'inappropriate item order','inappropriate use of line chart','inappropriate use of pie chart',
    'inconsistent binning size','inconsistent tick intervals','inverted axis','misrepresentation','truncated axis']
    .map(name=>({id:name,name,check:'Check the chart'}));
  const scope=vm.createContext({console, AbortController, URLSearchParams,
    document:{getElementById(id){if(!elements.has(id))elements.set(id,element());return elements.get(id);},
      querySelector:element,querySelectorAll:()=>[],createElement:element},
    window:{matchMedia:()=>({matches:false}),addEventListener(){}},
    CONFIG:{MAX_FILE_BYTES:10_000_000,USE_MOCK:true}, CATEGORIES:[],
    fetchModels:async()=>({names:[]}),createDrawing:element,
    findCategory:name=>categories.find(c=>c.id===name),
  });
  for(const name of ['api.js','quality.js','app.js'])vm.runInContext(fs.readFileSync(path.join(__dirname,'../public/js',name),'utf8'),scope);
  const scores=categories.map(category=>({category,score:0.1}));
  const base={modelVersion:'siglip',isMock:false,scores,warnings:[],disclaimer:'Experimental',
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
  assert.equal(p.elements.get('results-title').textContent,'Potentially misleading');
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
test('results offer the axis check; it runs only on request',()=>{
  const p=page();
  p.scope.showResults(p.base);
  assert.equal(p.elements.get('axis-offer').hidden,false);
  assert.equal(p.elements.get('axis-check').hidden,true);
  p.scope.showResults({...p.base,isMock:true});
  assert.equal(p.elements.get('axis-offer').hidden,true);
});
test('the axis check answer is shown for each status',()=>{
  const p=page();
  p.scope.showAxisCheck({status:'truncated',reason:'The value axis appears to start at 50, not at 0.'});
  assert.equal(p.elements.get('axis-check').hidden,false);
  assert.match(p.elements.get('axis-check-title').textContent,/may not start at zero/);
  assert.equal(p.elements.get('axis-check-what').hidden,false);
  p.scope.showAxisCheck({status:'from_zero',reason:'The bars start at 0 on the value axis.'});
  assert.match(p.elements.get('axis-check-title').textContent,/start at zero/);
  assert.equal(p.elements.get('axis-check-what').hidden,true);
  p.scope.showAxisCheck({status:'unknown',reason:'No axis could be read.'});
  assert.match(p.elements.get('axis-check-reason').textContent,/bar charts with readable numbers/);
});
test('a not-a-chart answer hides the axis offer',()=>{
  const p=page();
  p.scope.showResults(p.base);
  p.scope.showNotChart({modelVersion:'siglip',isMock:false,chartScore:0.1,message:'Not a chart',disclaimer:'x'});
  assert.equal(p.elements.get('axis-offer').hidden,true);
  assert.equal(p.elements.get('axis-check').hidden,true);
});
test('API parser reads the axis check and ignores a malformed one',()=>{
  const p=page();
  const raw={model_version:'siglip',is_mock:false,disclaimer:'x',
    issue_scores:p.categories.map(category=>({category:category.id,score:.2})),warnings:[],
    binary_score:.9,is_misleading:true,top_categories:[],category_score_type:'conditional_on_misleading',
    axis_check:{status:'truncated',reason:'r',lowest_tick:7.5}};
  assert.equal(p.scope.parseResponse(raw).axisCheck.lowestTick,7.5);
  assert.equal(p.scope.parseResponse({...raw,axis_check:{status:'weird'}}).axisCheck,null);
  assert.equal(p.scope.parseResponse({...raw,axis_check:undefined}).axisCheck,null);
});

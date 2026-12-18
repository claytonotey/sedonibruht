'use strict';
// Exercise the shipped script, generated controls and handlers. Keep media
// decoders, the rendering worker and the document interface isolated here.
const assert=require('node:assert/strict');
const vm=require('node:vm'),fs=require('node:fs');
const html=fs.readFileSync(require.resolve('../web/index.html'),'utf8');
const elements=new Map(),events={},messages=[],actions=new Set();
let raf=0;
function element(id){
  return {id,dataset:{},style:{setProperty(){}},options:Array.from({length:14},()=>({})),
    classList:{toggle(){},remove(){},add(){},contains:()=>false},value:'',hidden:true,
    closest(){return {dataset:{},contains:()=>false}},
    getContext:()=>({clearRect(){}}),replaceChildren(){},append(){},addEventListener(){},
    setAttribute(){},insertAdjacentHTML(){},focus(){},blur(){},
    set innerHTML(v){if(['settings','presets','tiles','tabs'].includes(id))parse(v)}
  };
}
function parse(s){
  for(const [,id] of s.matchAll(/ id="([\w-]+)"/g)){
    assert(!elements.has(id),'Duplicate id '+id);
    elements.set(id,element(id));
  }
  for(const [,a] of s.matchAll(/ data-act="([\w-]+)"/g))actions.add(a);
}
parse(html.split('type="text/plain"')[0]);
const $=id=>elements.get(id);
const body=element('body');
body.closest=()=>null;
const env={
  console,TextDecoder,TextEncoder,Blob,URL,URLSearchParams,performance,atob,btoa,
  document:{body,hidden:false,getElementById:$,querySelectorAll:()=>[],
    addEventListener(name,cb){events[name]=cb},createElement:element},
  window:{addEventListener(){}},localStorage:{getItem:()=>'cpu',setItem(){}},
  location:{pathname:'/',hash:'',protocol:'file:'},matchMedia:()=>({matches:false}),
  setInterval:()=>1,setTimeout:()=>1,clearInterval(){},clearTimeout(){},
  requestAnimationFrame:()=>++raf,cancelAnimationFrame(){},
  Worker:class{postMessage(m){messages.push(m)}}
};
vm.createContext(env);
const run=code=>vm.runInContext(code,env);
const app=html.split('<script>\n').pop().split('</script>')[0];
run(app);
assert.equal($('where').textContent,'CPU');
assert.deepEqual([messages[0].width,messages[0].height,messages[0].hz],[900,900,20]);
for(const a of actions)assert(app.includes("case '"+a+"'"),'No handler for '+a);
for(const id of ['loadFile','imageInput','depthInput','audioInput','capture'])
  assert.equal(typeof $(id).onchange,'function','Missing input binding for '+id);
const press=(key,flags={})=>events.keydown({key,code:'',target:body,preventDefault(){},...flags});
for(let i=1;i<=8;i++){
  press('F'+i);assert.equal(run('state.scene'),i);
  run('render()');
  assert.equal(messages.at(-1).width,900);
  assert.equal(messages.at(-1).height,900);
}
for(let i=1;i<=6;i++){
  press(String(i),{altKey:true});assert(run('activeTab===cards['+(i-1)+'][0]'));
}
press(' ');assert.equal(messages.at(-1).type,'pause');
press(' ');assert.equal(messages.at(-1).type,'resume');
press('r');assert(run('state.twistMode'));
press('g');assert(run('state.audioSpectrum'));
press('y');assert.equal(run('state.palette'),'Ember');
press('t');assert.equal(run('state.measure'),1);
press('l');assert(run('state.depthMode!==2'));
press('ArrowLeft');assert(run('state.slabMode!==0'));
press('r',{ctrlKey:true});assert.equal($('rev').textContent,'Stop reverse');
run('reverse=1;motionTick(liveFrame+80)');
assert.equal($('rev').textContent,'Trace in reverse');
async function pick(id,file){
  $(id).files=[file];await $(id).onchange();
}
(async()=>{
  run('audio.file=async f=>{audio.lastFile=f.name};loadOrbitImage=async f=>({name:f.name})');
  await pick('audioInput',{name:'local.wav'});
  assert.equal(run('audio.lastFile'),'local.wav');
  await pick('imageInput',{name:'seed.png'});
  await pick('depthInput',{name:'depth.png'});
  assert.equal(run('state.domain'),4);
  assert.equal(messages.at(-1).image.name,'seed.png');
  assert.equal(messages.at(-1).depth.name,'depth.png');
  await run("perform('clearImage')");
  const view=new Blob([run("JSON.stringify({format:'sedonibruht-web',version:1,kind:'view',state:basic(2)})")]);
  await pick('loadFile',view);
  assert.equal($('title').textContent,'Embers',$('toast').textContent);
  assert.equal(run('state.scene'),0);
  console.log('Packed page controls, shortcuts, local file routing and view import passed.');
})().catch(e=>{console.error(e);process.exitCode=1});

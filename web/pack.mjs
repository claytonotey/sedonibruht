// Rebuild the offline browser app using only Node's standard library.
import {readFileSync as read,writeFileSync as write} from 'node:fs';
const file = name=>new URL(name,import.meta.url);
const get = name=>read(file(name),'utf8');
const kernels={};
for(const key of ['sedonibruht','sbsms','reelsort','galaxy','galaxy/m2l']){
  const root='../apps/'+key+'/';
  kernels[key]={code:get(root+'kernel.wgsl'),vector:JSON.parse(get(root+'vector.json'))};
}
const prefix=kernels.sedonibruht.code.split('// END_SED_MATH');
if(prefix.length!==2)throw Error('Missing math boundary');
const localPaths=['veil','crosscurrent','embers','classic'];
const previews=localPaths.map(key=>'data:image/webp;base64,'+read(file('assets/'+key+'.webp')).toString('base64'));
const common=['geometry.js','colour.js'].map(get).join('\n');
const renderer=get('renderer.js'),parts=renderer.split('// END_SHARED_SAMPLING');
if(parts.length!==2)throw Error('Missing sampling boundary');
const worker=get('cpu.in.js').replace('/* GEOMETRY */',()=>[common,parts[0],get('../apps/sedonibruht/step.js')].join('\n'));
const registry='/* Galaxy kernels and reference data derive from JZ-FMM.\n'+get('../apps/galaxy/LICENSE-JZ-FMM')+
  '*/\nconst kernelRegistry='+JSON.stringify(kernels)+';\n';
const program=['"use strict";',registry,common,
  'const sceneImages='+JSON.stringify(previews)+';',
  'const renderCode='+JSON.stringify([prefix[0],get('colour.wgsl'),get('render.wgsl')].join('\n'))+';',
  ...['compute.js','../apps/galaxy/validate.js','renderer.js','audio.js','journey.js','screen.js','controller.js','panels.js','ui.js','controls.js','keys.js'].map(get)].join('\n');
for(const s of [worker,program]){
  if(/<\/script/i.test(s))throw Error('Unexpected script tag');
  new Function(s);
}
write(file('engine.js'),worker);
write(file('registry.js'),registry);
write(file('index.html'),get('page.html.in').replace('/* CSS */',()=>get('layout.css')).replace('/* WORKER */',()=>worker).replace('/* PROGRAM */',()=>program));

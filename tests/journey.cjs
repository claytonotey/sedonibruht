'use strict';
// node tests/journey.cjs [path-to-compiled-scout]
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {execFileSync}=require('node:child_process');
const os=require('node:os');
global.Flight=require('../web/geometry.js').Flight;
const colour=require('../web/colour.js'),Journey=require('../web/journey.js');
const defaults=()=>({...Flight.defaults(),...colour.defaults(),v:0,domain:0,radiusIndex:0,
  invertDepth:false,renderOrder:0,depthMix:.5,imageLevel:6,depth:0,responsiveness:.5,speed:.6,
  frozen:false,audioProfile:1,audioMode:0,audioColor:false,twistMode:false});
let view=defaults(),elapsed=0,seq=0;
const storage=new Map(),timers=new Map(),files=[];
global.localStorage={getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)};
Object.defineProperty(global,'performance',{value:{now:()=>elapsed*1000}});
global.requestAnimationFrame=fn=>{timers.set(++seq,fn);return seq};
global.cancelAnimationFrame=i=>timers.delete(i);
function dt(t){
  elapsed+=t;
  const pending=[...timers.values()];timers.clear();for(const fn of pending)fn();
}
global.document={createElement:()=>({click(){files.push(this)}}),addEventListener(){},removeEventListener(){}};
URL.createObjectURL=blob=>blob;URL.revokeObjectURL=()=>{};
let lastMsg='';
const controls={getState:()=>view,applyState:s=>{view={...defaults(),...s}},status:m=>lastMsg=m};
function file(s){return new Blob([typeof s==='string'?s:JSON.stringify(s)])}
function save(fn){
  const before=files.length,timeout=global.setTimeout;
  global.setTimeout=()=>0;
  try{fn()}finally{global.setTimeout=timeout}
  assert.equal(files.length,before+1);return files.at(-1).href;
}
async function test(){
  const j=new Journey(controls);
  const first=j.hash();assert(first.startsWith('#s2='));
  view.twist=32;j.changed();view.twist=27;j.changed();j.back();
  assert.equal(view.twist,65);assert(j.canForward);j.forward();assert.equal(view.twist,27);
  j.bookmark('A');view.hidden[2]=6;view.twist=48;j.changed();
  const reopened=new Journey(controls);
  assert.equal(reopened.bookmarks[0].state.twist,27);assert.equal(reopened.bookmarks[0].state.hidden[2],0);reopened.dispose();
  j.restore(0);assert.equal(view.twist,27);j.remove(0);assert.equal(j.bookmarks.length,0);
  assert(j.loadHash(first));assert.equal(j.hash(),first);
  assert(!j.loadHash('#s2=bad:junk'));assert(!j.loadHash('#v=1'));
  j.start();assert(j.recording);view.twist=34;j.changed();dt(.12);dt(.28);
  view.twist=44;j.changed();dt(.6);j.stop();
  assert(j.hasReplay);assert.equal(j.duration,1);
  const replay=save(()=>j.saveReplay());
  j.play();assert.equal(view.twist,65);dt(.15);assert.equal(view.twist,34);
  j.pause();assert(j.paused);dt(2);assert(Math.abs(j.time-.15)<1e-9);j.seek(.45);assert.equal(view.twist,44);
  j.setRate(2);j.play();dt(.4);assert(!j.playing);assert.equal(j.time,1);
  j.play();view.twist=37;j.changed();assert(!j.playing);dt(1);assert.equal(view.twist,37);
  const bookmark=save(()=>j.saveView());
  const data=JSON.parse(await bookmark.text());assert(!Object.hasOwn(data.state,'mod'));
  assert(await j.load(replay));assert.equal(j.duration,1);assert.equal(view.twist,65);
  assert(await j.load(bookmark));assert.equal(view.twist,37);
  const bad=JSON.parse(await replay.text());bad.frames[1][0]=-10;
  assert(!await j.load(file(bad)));assert.equal(view.twist,37);assert.equal(j.duration,1);
  for(const change of [{axes:[[1,2]]},{qDir:'oops'},{hidden:[1,2]},{twist:NaN},{palette:'<bad>'}]){
    assert(!await j.load(file({...data,state:{...data.state,...change}})));assert.equal(view.twist,37);
  }
  assert(!await j.load({size:33*1024*1024,arrayBuffer(){throw Error('oversized file was read')}}));
  assert(lastMsg.includes('32 MiB'));
  const raw=JSON.parse(await bookmark.text());raw.state=JSON.parse('{"__proto__":{"bad":true},"twist":73}');
  assert(await j.load(file(raw)));assert.equal(view.twist,73);assert.equal({}.bad,undefined);

  // Check transport logic for video, without browser permissions or encoders.
  const track={stopped:false,stop(){this.stopped=true}};
  const canvas={width:900,height:900,captureStream(hz){assert.equal(hz,20);return {getTracks:()=>[track]}}};
  global.MediaRecorder=class{
    static isTypeSupported(s){return s==='video/webm'}
    constructor(stream,opts){this.mimeType=opts.mimeType}
    start(){this.state='recording'}
    stop(){this.state='inactive';this.ondataavailable({data:new Blob(['frame'])});this.onstop()}
  };
  j.video(()=>canvas,20);assert(j.filming);const clip=save(()=>j.video());
  assert(!j.filming);assert.equal(clip.type,'video/webm');assert(track.stopped);
  console.log('History, local bookmarks, links, transport, file validation and mock video capture passed.');

  const nativeViews=[];
  for(let preset=0;preset<=8;preset++){
    view={...defaults(),...Flight.preset(preset),domain:preset%4,depth:preset%4};
    if(preset===5)Flight.steer(view,.11,-.15,.21);
    if(preset===8){
      Flight.turn(view,.1,.2,0);
      for(const recipe of ['palette','measure','colourAxis'])colour.random(view,recipe,()=>.45);
    }
    const old=Flight.geometry(view);
    const desktop=save(()=>j.saveDesktopView());
    nativeViews.push(desktop);
    assert(await j.load(desktop),lastMsg);
    const fresh=Flight.geometry(view);
    for(const k of ['q0','u','center','px','py','sx','sy'])assert(old[k].every((x,i)=>Math.abs(x-fresh[k][i])<1e-9),k+' mismatch at '+preset);
    assert.equal(old.steps,fresh.steps);
  }
  view.domain=4;assert.equal(j.saveDesktopView(),false);assert(lastMsg.includes('Image'));
  view=defaults();j.start();
  for(let i=1;i<=8;i++){dt(.08);Object.assign(view,Flight.preset(i));j.changed()}
  dt(.3);j.stop();
  const nativeTour=save(()=>j.saveDesktopReplay());
  const timeline=j.frames;
  assert(await j.load(nativeTour),lastMsg);assert.equal(j.frames.length,timeline.length);
  assert.equal(j.frames.at(-1)[1].scene,8);
  assert(Math.abs(j.duration-timeline.at(-1)[0])<1e-6);
  assert((await nativeTour.text()).includes('DELTA 1'));
  console.log('Native desktop export and reimport passed for eight presets, legacy camera, custom twist, palette and tour.');

  if(process.argv[2]){
    const temp=fs.mkdtempSync(path.join(os.tmpdir(),'web-replay-'));
    try{
      execFileSync(path.resolve(process.argv[2]),['--scout',temp],{
        input:'preview 512\nkeep\nu 20 1 0 0 1\npreview\nquit\n',cwd:temp,stdio:['pipe','ignore','pipe']});
      const files=fs.readdirSync(temp);
      for(const [index,view] of nativeViews.entries()){
        const location=path.join(temp,'browser-'+index+'.params');
        fs.writeFileSync(location,Buffer.from(await view.arrayBuffer()));
        execFileSync(path.resolve(process.argv[2]),['--scout',temp,'--restore',location],{
          input:'quit\n',cwd:temp,stdio:['pipe','ignore','pipe']});
      }
      console.log('Desktop restore accepted nine generated .params files.');
      const data=ext=>fs.readFileSync(path.join(temp,files.find(f=>f.endsWith(ext))));
      const params=data('-latest.params');
      assert(await j.load(new Blob([params])),lastMsg);assert(Math.abs(view.twist-20)<.01);
      assert(view.axes.length===16);assert.equal(view.v,-1);
      const bytes=data('.replay');assert(bytes.includes('DELTA 1'));
      assert(await j.load(new Blob([bytes])),lastMsg);
      assert(j.frames.length>=5&&j.frames[0][1].twist===0);
      j.seek(j.duration);assert(Math.abs(view.twist-20)<.01);j.takeover();
      const before=j.hash();
      bytes[bytes.indexOf('scout-start')]=120;
      assert(!await j.load(new Blob([bytes])));assert(lastMsg.includes('checksum'));
      assert.equal(j.hash(),before);
      assert(!await j.load(new Blob([params.subarray(0,params.length-8)])));
      assert.equal(j.hash(),before);
      console.log('Desktop .params and .replay import, delta reconstruction, checksums and corruption rejection passed.');
    }finally{fs.rmSync(temp,{recursive:true,force:true})}
  }
  j.dispose();
}
test().catch(e=>{console.error(e);process.exitCode=1});

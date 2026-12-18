'use strict';
const $=id=>document.getElementById(id),all=selector=>document.querySelectorAll(selector);
const canvas=$('cpuCanvas'),gpuCanvas=$('gpuCanvas'),ctx=canvas.getContext('2d',{alpha:false});
const SIZE=900,HZ=20;
let accelerator=null,executor=null,deviceSession=0,deviceRef=null,worker=null,failed=false;
let id=0,pendingDraw=0,pendingColor=0,reverse=-1,lastFrame=null;
let lastStats=0,frameCount=0,orbitCount=0,lastTime=0;
const images={image:null,depth:null},imageNames={image:'',depth:''};
const defaultInfo='Fixed 900 × 900 grid, targeting 20 Hz.';
if(location.pathname.includes('/mathpad/sedonibruht/')&&location.protocol!=='file:')$('home').hidden=false;
function resetSizing(){
  lastStats=frameCount=orbitCount=lastTime=0;lastFrame=null;
  $('fps').textContent='— Hz';$('throughput').textContent='';
}
function compact(n){return n>=1e9?(n/1e9).toFixed(2)+'B':n>=1e6?(n/1e6).toFixed(2)+'M':n>=1000?(n/1000).toFixed(1)+'k':String(Math.round(n))}
function displayStats(){
  const f=lastFrame;
  $('navHud').hidden=!state.navVisible;$('memHud').hidden=!state.memVisible;
  const fmt=v=>v.toFixed(3);
  if(state.navVisible){
    const g=Flight.geometry(state);
    const lines=[
      ['Center  '+fmt(state.x)+'  '+fmt(state.y),'Depth   '+fmt(state.z)+'  '+fmt(state.w),'Zoom    '+fmt(state.zoom)+'×'],
      ['Bank    '+Flight.names.banks[state.bank],'Twist   '+fmt(state.twist)+'°','u       '+Flight.dir(state).map(x=>x.toFixed(2)).join(' ')],
      ['Plane   '+Flight.names.planes[state.plane],'Steps   '+g.steps,'q₀      '+fmt(state.qReal)+'  +  '+fmt(state.qImag)+' v']
    ];
    $('navHud').textContent=lines[state.hudPage].join('\n');
  }
  const data=f?[$('where').textContent+' · '+(f.ms||0).toFixed(1)+' ms per frame',compact(f.retained||0)+' retained candidates',((f.cacheBytes||0)/1048576).toFixed(1)+' MiB in render buffers']:[];
  $('memHud').textContent=data.join('\n');$('stats').textContent=data.join(' · ');
}
function showFrame(f,hardware){
  if(failed||f.width!==SIZE||f.height!==SIZE)return;
  if(!hardware)ctx.putImageData(new ImageData(f.pixels,SIZE,SIZE),0,0);
  canvas.classList.toggle('front',hardware);gpuCanvas.hidden=!hardware;
  $('msg').hidden=true;$('save').disabled=false;$('video').disabled=false;
  const now=performance.now(),dt=now-lastTime;
  if(!lastStats||dt>1500){lastStats=now;frameCount=0;orbitCount=0}
  else if((f.samples!==lastFrame?.samples||f.id!==lastFrame?.id)&&dt>0){
    frameCount++;
    orbitCount+=Math.max(0,f.samples-(lastFrame?.id===f.id?lastFrame.samples:0));
  }
  lastTime=now;lastFrame=f;
  $('samples').textContent=compact(f.samples)+' orbits';
  if(state.frozen&&reverse<0&&!state.animate&&!journey?.playing){
    $('throughput').textContent=compact(f.retained||0)+' retained';$('fps').textContent='Hold';
  }else if(now-lastStats>=650){
    const d=1000/(now-lastStats);
    $('fps').textContent=(frameCount*d).toFixed(1)+' Hz';
    $('throughput').textContent=compact(orbitCount*d)+'/s';
    frameCount=0;orbitCount=0;lastStats=now;
  }
  if(activeTab==='system'||state.memVisible)displayStats();
}
function transferImages(){
  worker?.postMessage({type:'image',...images});
}
function beginView(){
  if(imageNames.image||imageNames.depth)transferImages();
  render();
}
function render(){
  if(failed||!worker)return;
  const msg={...state,type:'render',id:++id,width:SIZE,height:SIZE,hz:HZ,reverse,paused:state.frozen||reverse>=0||document.hidden};
  worker.postMessage(msg);
}
function scheduleRender(){
  if(!pendingDraw)pendingDraw=requestAnimationFrame(()=>{pendingDraw=0;render()});
}
function signalPause(){
  worker?.postMessage({type:document.hidden||state.frozen||reverse>=0?'pause':'resume',id});
  lastStats=0;
  $('fps').textContent=state.frozen?'Hold':'— Hz';
  $('throughput').textContent=state.frozen&&lastFrame?compact(lastFrame.retained||0)+' retained':'';
}
function recolor(){
  if(pendingColor)return;
  pendingColor=requestAnimationFrame(()=>{
    pendingColor=0;
    if(pendingDraw||!worker||document.hidden)return;
    const msg={type:'recolor',id};
    for(const k of Object.keys(OrbitColour.defaults()))msg[k]=state[k];
    worker.postMessage(msg);
  });
}
function screenshot(){
  if(!lastFrame||failed){status('Waiting for the first frame');return}
  accelerator?.capture();
  (accelerator?gpuCanvas:canvas).toBlob(b=>{
    if(!b){status('PNG capture failed');return}
    const a=document.createElement('a');
    a.href=URL.createObjectURL(b);a.download='sedonibruht-'+Date.now()+'.png';a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),30000);
  },'image/png');
}


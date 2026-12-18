'use strict';
const held=new Set(),pointers=new Map();
let shift=false,ctrl=false,alt=false,liveFrame=0,tickHandle=0;
function fineGain(e){return e?.shiftKey||shift||state.fine ? .02 : 1}
function modifierSlot(e){
  return ((e?e.ctrlKey:ctrl)?1:0)+((e?e.altKey:alt)?2:0)||state.slot;
}
function vectorOf(key,n){
  const row=Array.from({length:n},(_,i)=>$(key+i).valueAsNumber);
  if(row.some(v=>!Number.isFinite(v)||Math.abs(v)>1e4))throw Error('Use a finite value from −10,000 to 10,000 in each field.');
  delete $(key+'0').closest('.coord').dataset.dirty;return row;
}
function cancelMotion(){state.animate=false;reverse=-1}
function motion(fn){
  cancelMotion();fn();changed();
}
function freeze(){
  if(journey.playing){journey.pause();return}
  if(reverse>=0){reverse=-1;state.frozen=true;changed();return}
  state.frozen=!state.frozen;
  if(state.frozen)state.animate=false;
  changed('pause');
}
function refreshKeys(){
  all('[data-flight]').forEach(el=>el.classList.toggle('down',held.has(el.dataset.flight)));
}
function releaseInputs(){
  held.clear();pointers.clear();shift=ctrl=alt=false;refreshKeys();
}
function startFlight(k){
  if(held.has(k))return;
  held.add(k);cancelMotion();refreshKeys();
  moveFlight(.04);
}
function moveFlight(dt){
  const axis=(a,b)=>Number(held.has(a))-Number(held.has(b));
  const f=axis('w','s'),r=axis('d','a'),u=axis('e','q');
  if(f||r||u){Flight.fly(state,f,r,u,dt,modifierSlot(),fineGain());changed()}
}
function motionTick(now){
  const dt=Math.min(.1,Math.max(0,(now-liveFrame)/1000));
  liveFrame=now;
  if(document.hidden||$('help').open)return;
  if(held.size)moveFlight(dt);
  else if(reverse>=0){
    reverse+=dt*Math.max(.08,state.speed);
    if(reverse>1){reverse=-1;status('Reverse trace complete')}
    refreshPlay();scheduleRender();
  }else if(state.animate&&!journey.playing){
    let z=state.z+(state.movieForward?1:-1)*state.speed*dt;
    if(z>1.5||z< -1.5){state.movieForward=z<0;z=clamp(z,-1.5,1.5)}
    state.z=z;changed('render',journey.recording);
  }
}
function rollDrag(from,to,center){
  const dx=to.x-from.x,dy=to.y-from.y;
  if(center)return -180*dx;
  const t=clamp(-(from.x*dx+from.y*dy)/(dx*dx+dy*dy||1),0,1);
  if(Math.hypot(from.x+dx*t,from.y+dy*t)<.04)return 0;
  return -Math.atan2(from.x*to.y-from.y*to.x,from.x*to.x+from.y*to.y)*180/Math.PI;
}
function point(e){
  const rect=canvas.getBoundingClientRect();
  return {x:(e.clientX-rect.left)/rect.width-.5,y:(e.clientY-rect.top)/rect.height-.5};
}
function grip(){
  const [p,q]=pointers.values();
  return q?{x:(p.x+q.x)/2,y:(p.y+q.y)/2,d:Math.hypot(p.x-q.x,p.y-q.y)}:p;
}
function bindCanvas(){
  canvas.oncontextmenu=e=>e.preventDefault();
  canvas.onpointerdown=e=>{
    if(e.button>2)return;
    canvas.focus({preventScroll:true});canvas.setPointerCapture(e.pointerId);
    const p=point(e);p.button=e.button;p.center=Math.hypot(p.x,p.y)<.04;pointers.set(e.pointerId,p);
    e.preventDefault();
  };
  canvas.onpointermove=e=>{
    const p=pointers.get(e.pointerId);
    if(!p)return;
    const from=grip();pointers.set(e.pointerId,{...p,...point(e)});
    const to=grip(),dx=to.x-from.x,dy=to.y-from.y,g=fineGain(e),slot=modifierSlot(e);
    if(!dx&&!dy&&from.d===to.d)return;
    motion(()=>{
      if(pointers.size>=2){
        Flight.pan(state,dx,dy);
        if(to.d>0&&from.d>0)Flight.zoom(state,to.d/from.d,to.x,to.y);
      }else if(e.pointerType==='touch'&&state.twistMode)Flight.steer(state,dx*g,dy*g,0,slot);
      else if(p.button===0&&e.ctrlKey&&!e.altKey)Flight.roll(state,g*rollDrag(from,to,p.center));
      else if(p.button===0)Flight.pan(state,dx*g,dy*g);
      else if(state.twistMode)Flight.steer(state,p.button===2?dx*g:0,p.button===2?dy*g:0,p.button===1?dx*g:0,slot);
      else if(p.button===2)Flight.turn(state,dx*g,dy*g,slot);
      else if(p.button===1)Flight.roll(state,g*rollDrag(from,to,p.center),slot);
    });
  };
  canvas.onpointerup=canvas.onpointercancel=canvas.onlostpointercapture=e=>pointers.delete(e.pointerId);
  canvas.ondblclick=()=>perform('home');
  canvas.addEventListener('wheel',e=>{
    e.preventDefault();const p=point(e),slot=modifierSlot(e);
    const ticks=-clamp(e.deltaY*(e.deltaMode===1?25:e.deltaMode===2?300:1),-450,450)/100*fineGain(e);
    motion(()=>{
      if(state.twistMode)state.twist+=ticks*.035*180/Math.PI;
      else if(slot)Flight.travel(state,.02*ticks,0,slot);
      else Flight.zoom(state,Math.pow(.8,-.25*ticks),p.x,p.y);
    });
  },{passive:false});
}
const shortcuts=[
 ['Camera and flight',[
   ['Pan / turn / roll','Left / right / middle drag'],['Zoom toward cursor','Wheel'],['Switch View and Twist','R'],['Adjust twist','Alt [ or ]'],['Steer twist in Twist mode','Right or middle drag'],['Forward / backward','W / S'],['Left / right','A / D'],['Down / up','Q / E'],['Fine movement','Hold Shift'],['Select bank','Ctrl 1–4 or `'],['Hidden pair','Ctrl, Alt, or both'],['Travel in hidden pair','Modifier + wheel'],['Map / change signs','Ctrl ` / Ctrl Alt `'],['Reset camera / reset scene','O or Home / Shift R'],['Set q₀ / focus q₀','K or Enter / End']]],
 ['Orbits and depth',[
   ['Desktop scenes','F1–F8'],['Freeze / resume','Space'],['Reverse trace','Ctrl R'],['Seed plane / q₀ direction','3 / 4'],['Screen plane / slab','5 / 6'],['Escape radius / domain','7 / 8'],['Real / imaginary q₀','9 0 / Alt 9 0'],['Image level / depth mix','1 2 / Shift 1 2'],['Depth 1 / depth 2','J L or ↑ ↓ / ← →'],['Slice width / thickness','Z X / C V'],['Depth sweep / rate','F9 / ; ’'],['Hard / full projection','F10 / Ctrl P'],['Responsiveness / orbit order','Page Up or Down / Ctrl B']]],
 ['Color and audio',[
   ['Measure / palette / axis','T / Y / U'],['Previous / randomize','Hold Shift / Ctrl'],['Mode / octave gate','P / Shift O'],['Exposure','− +'],['Select / adjust knob','F / [ ]'],['Spectrum / color / note labels','G / Ctrl G / B'],['Audio mode / slop','N / , .'],['Audio profile','Shift F5–F8']]],
 ['Session and display',[
   ['Save image / bookmark','Ctrl S or F12 / Ctrl D'],['Record or finish a path','Ctrl Shift D'],['Pause replay / adjust rate','Space / − +'],['Navigation / memory / detail','H / M / I'],['Show or hide sidebars','Backslash'],['Fullscreen','Alt Enter or F11'],['Switch control group','Alt 1–6'],['Controls / shortcuts','Tab on image / ?'],['Exit overlay or replay','Esc']]]
];
function help(about){
  releaseInputs();
  $('helpTitle').textContent=about?'Sedonibruht · Web 2.0.0':'Keyboard shortcuts';
  $('helpBody').innerHTML=about?
    '<p>Each curve is built from orbits in a sixteen-dimensional number system. Bright places collect more visits. Let a scene settle, then freeze it and turn the camera.</p><p class="formula">q′ = ((q u) q) <span style="text-decoration:overline">u</span> + c</p><p>At zero twist this becomes q² + c. Twist changes the multiplier u. The initial point q₀ and the sampling plane for c live in Orbits.</p><p>The square stays at 900 × 900. Your browser runs the calculation locally using WebGPU or the CPU worker. The desktop version has a larger orbit cache and different sampling and color normalization.</p><p>Studio saves views, replays and silent video. Your source images and sound stay on this device. Use System for hardware checks.</p>':
    '<p class="note">The side panels include alternatives for keys reserved by your browser. Press Tab to navigate controls. When the image has focus, Tab cycles the control groups.</p>'+shortcuts.map(([t,rows])=>'<h3>'+t+'</h3><div class="legend">'+rows.map(([a,b])=>'<span>'+a+'</span><span>'+b+'</span>').join('')+'</div>').join('');
  $('help').showModal();
}
async function perform(a){
  try{
    const s=state,j=journey;
    switch(a){
      case 'clean':document.body.classList.toggle('clean');drawer();break;
      case 'dismiss':drawer();break;
      case 'controls':case 'scenes':drawer(a);break;
      case 'about':case 'keys':help(a==='about');break;
      case 'close':$('help').close();break;
      case 'fullscreen':
        if(document.fullscreenElement)await document.exitFullscreen();
        else if(document.documentElement.requestFullscreen)await document.documentElement.requestFullscreen();
        else{document.body.classList.toggle('clean');drawer()}
        break;
      case 'system':showPanel(a,true);break;
      case 'checks':await checkKernels();break;
      case 'retry':$('device').value='auto';$('device').onchange();break;
      case 'capture':$('capture').click();break;
      case 'freeze':freeze();break;
      case 'png':screenshot();break;
      case 'viewMode':case 'twistMode':setField('twistMode',a==='twistMode');break;
      case 'reset':usePreset(s.v,s.scene);break;
      case 'home':motion(()=>{
        Flight.home(s);
        if(!s.scene)for(const k of ['zoom','yaw','pitch'])s[k]=legacy[s.v][k];
      });break;
      case 'focus':motion(()=>Flight.focus(s));break;
      case 'commit':motion(()=>Flight.commit(s));status('Set q₀ to the camera position');break;
      case 'setdir':{
        const v=vectorOf('u',4);if(Math.hypot(...v)<1e-10)throw Error('Choose a nonzero direction.');
        motion(()=>Flight.setAxis(s,7,v));break;
      }
      case 'sethidden':motion(()=>s.hidden=vectorOf('hidden',12));break;
      case 'setq':case 'zeroq':motion(()=>Flight.setQ0(s,a==='setq'?vectorOf('q',16):Array(16).fill(0)));break;
      case 'setPosition':motion(()=>Flight.setPosition(s,vectorOf('position',16)));break;
      case 'steerL':case 'steerR':case 'steerU':case 'steerD':case 'steerZ':case 'steerZ2':{
        const v=.03*fineGain();
        motion(()=>Flight.steer(s,a==='steerL'?-v:a==='steerR'?v:0,a==='steerU'?-v:a==='steerD'?v:0,a==='steerZ'?-v:a==='steerZ2'?v:0));break;
      }
      case 'randomPalette':case 'randomAxis':case 'randomMeasure':
        OrbitColour.random(s,({randomPalette:'palette',randomAxis:'colourAxis',randomMeasure:'measure'})[a]);
        changed('color');break;
      case 'reverse':
        s.animate=false;reverse=reverse>=0?-1:0;changed();break;
      case 'image':$('imageInput').click();break;
      case 'depthMap':$('depthInput').click();break;
      case 'clearImage':
        images.image=images.depth=null;imageNames.image=imageNames.depth='';transferImages();
        if(s.domain===4)s.domain=0;changed();break;
      case 'mic':await audio.mic();break;
      case 'listen':await audio.toggle();break;
      case 'silence':audio.stop();break;
      case 'soundFile':$('audioInput').click();break;
      case 'back':j.back();break;
      case 'forward':j.forward();break;
      case 'bookmark':
        if(j.bookmark($('markName').value.trim()||activeName()+' · '+(j.bookmarks.length+1)))$('markName').value='';
        break;
      case 'copy':
        if(location.protocol==='blob:'){j.saveView();status('Saved a view file for this offline session');break}
        history.replaceState(null,'',j.hash());
        if(navigator.clipboard?.writeText){await navigator.clipboard.writeText(location.href);status('View link copied')}
        else status('Copy the view link from the address bar.');
        break;
      case 'load':$('loadFile').click();break;
      case 'saveView':j.saveView();break;
      case 'saveReplay':j.saveReplay();break;
      case 'nativeView':j.saveDesktopView();break;
      case 'nativePath':j.saveDesktopReplay();break;
      case 'record':if(j.recording)j.stop();else j.start();break;
      case 'play':if(j.playing)j.pause();else j.play();break;
      case 'takeover':j.stop();break;
      case 'video':await j.video(()=>accelerator?gpuCanvas:canvas,HZ);break;
    }
  }catch(e){status(String(e.message||e).slice(0,180))}
}
function bindUI(){
  document.addEventListener('click',e=>{
    const b=e.target.closest('button');
    if(!b||b.disabled)return;
    // Release pointer focus so Space freezes the scene after clicking a preset.
    // Keyboard users keep normal button and Tab behavior.
    if(e.detail>0&&b===document.activeElement)b.blur();
    const d=b.dataset;
    if(d.act)perform(d.act);
    if(d.tab)showPanel(d.tab);
    if(d.view!==undefined)usePreset(+d.view,0);
    if(d.preset)usePreset(-1,+d.preset);
    if(d.swatch!==undefined)setField('palette',OrbitColour.palettes[+d.swatch]);
    if(d.flight&&e.detail===0){startFlight(d.flight);held.delete(d.flight);refreshKeys()}
  });
  $('shade').onclick=()=>drawer();
  all('[data-flight]').forEach(el=>{
    const k=el.dataset.flight;
    el.onpointerdown=e=>{el.setPointerCapture(e.pointerId);startFlight(k)};
    el.onlostpointercapture=el.onpointerup=el.onpointercancel=()=>{held.delete(k);refreshKeys()};
  });
  $('markName').onkeydown=e=>{if(e.key==='Enter'){perform('bookmark');e.preventDefault()}};
  window.addEventListener('resize',()=>{if(!narrow()||(!isMobile()&&document.body.classList.contains('controls')))drawer()});
  window.addEventListener('blur',releaseInputs);
  window.addEventListener('hashchange',fromHash);
  document.addEventListener('visibilitychange',()=>{
    releaseInputs();signalPause();
    if(!document.hidden){recolor();liveFrame=performance.now()}
  });
  window.addEventListener('pagehide',e=>{
    releaseInputs();
    if(journey.filming)perform('video');
    if(e.persisted)audio.stop();
    else {journey.dispose();audio.destroy();clearDevice();clearInterval(tickHandle)}
  });
}


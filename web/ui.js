'use strict';
const legacy=[
  {name:'Veil',twist:65,yaw:15,pitch:86,zoom:1.08,palette:'lagoon'},
  {name:'Crosscurrent',twist:45,yaw:-51,pitch:-46,zoom:1.10,palette:'iris'},
  {name:'Embers',twist:86,yaw:67,pitch:0,zoom:1.18,palette:'ember'},
  {name:'Classic',twist:0,yaw:0,pitch:0,zoom:.95,palette:'silver'}
];
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x)),cycle=(x,n,d=1)=>(x+n+d)%n;
const activeName=()=>state.scene?Flight.names.scenes[state.scene-1]:legacy[state.v]?.name||'Custom';
const round=(x,n=3)=>Number(x.toFixed(n));
const styleFields=Object.keys(OrbitColour.defaults());
const noRender=['twistMode','fine','knob','slot','bank','navVisible','memVisible','hudPage','speed','movieForward'];
let activeTab='view',toastTimer,linkTimer,journey,audio,lastBook='',lastSquare=null;
function basic(v=0,scene=0){
  const {name,...look}=legacy[v]||legacy[0];
  return {...Flight.preset(scene),...OrbitColour.defaults(),...(scene?{palette:'Aurora'}:look),
    v:scene?-1:v,domain:scene?3:0,radiusIndex:0,depth:0,renderOrder:0,responsiveness:.5,
    imageLevel:6,depthMix:.5,invertDepth:false,useSobel:true,
    audioColor:false,audioProfile:1,audioMode:0,audioSlop:OrbitAudio.slops[1],audioNotes:true,audioSpectrum:false,
    frozen:false,twistMode:false,fine:false,navVisible:false,memVisible:false,hudPage:0,animate:false,movieForward:true,speed:.34};
}
let state=basic();
function normalize(s){
  Flight.sanitize(s);
  for(const [k,f] of fields){
    if(f.type==='select'&&!f.values)s[k]=clamp(Math.round(s[k]),0,f.labels.length-1);
    if(f.type==='range'&&!Flight.bounds[k])s[k]=clamp(f.step===1?Math.round(s[k]):s[k],f.min,f.max);
    if(f.type==='check')s[k]=!!s[k];
  }
  if(!OrbitColour.palettes.includes(s.palette))s.palette='lagoon';
  s.v=s.scene?-1:clamp(s.v|0,0,3);
  return s;
}
function status(msg){
  clearTimeout(toastTimer);
  const parent=narrow()?document.body:$('viewport');
  if($('toast').parentNode!==parent)parent.append($('toast'));
  $('toast').textContent=String(msg);$('toast').hidden=false;
  toastTimer=setTimeout(()=>{$('toast').hidden=true},3200);
}
function labelButton(id,name,ic){
  const b=$(id);if(b.dataset.label===name)return;
  b.dataset.label=name;b.replaceChildren();if(ic)b.insertAdjacentHTML('afterbegin',icon(ic));b.append(name);
}
function isMobile(){return matchMedia('(max-width:820px)').matches}
function narrow(){return matchMedia('(max-width:1080px)').matches}
function drawer(name=''){
  document.body.classList.remove('scenes','controls');
  const open=name==='scenes'&&narrow()||name==='controls'&&isMobile();
  if(open){document.body.classList.add(name);document.body.classList.remove('clean')}
  $('shade').hidden=!open;
  $('unhide').hidden=!document.body.classList.contains('clean');
  $('left').inert=!!open&&name!=='scenes';$('right').inert=!!open&&name!=='controls';
  $('bench').inert=$('mobile').inert=!!open;
}
function showPanel(tab,open=false){
  activeTab=tab;
  for(const [name] of cards)$('panel-'+name).hidden=name!==tab;
  all('[data-tab]').forEach(el=>el.setAttribute('aria-pressed',el.dataset.tab===tab));
  $('settings').scrollTop=0;
  if(open){document.body.classList.remove('clean');drawer('controls')}
  if(tab==='system')displayStats();
  refresh();
}
function link(){
  clearTimeout(linkTimer);
  linkTimer=setTimeout(()=>{
    if(!journey||journey.playing)return;
    try{history.replaceState(null,'',journey.hash())}catch{}
  },350);
}
function fromHash(){
  if(location.hash.startsWith('#s2='))return journey.loadHash(location.hash);
  const params=new URLSearchParams(location.hash.slice(1));
  if(!params.size)return;
  const s=basic(clamp(+params.get('v')|0,0,3));
  for(const k of ['yaw','pitch','twist','plane','axis','zoom','x','y','depth']){
    if(params.has(k)&&Number.isFinite(+params.get(k)))s[k]=+params.get(k);
  }
  if(params.has('palette'))s.palette=params.get('palette');
  applyState(s);
}
function rangeStyle(el){
  const part=(el.value-el.min)/(el.max-el.min||1);
  el.style.setProperty('--fill',clamp(part,0,1)*100+'%');
}
function reflect(k,f){
  const el=$(k),v=state[k];
  if(f.type==='select'){el.value=String(v);return}
  if(f.type==='check'){el.checked=v;return}
  const val=$(k+'Val');
  if(val!==document.activeElement)val.value=round(v,f.step===1?0:4);
  el.value=f.log?Math.log(v/f.min)/Math.log(f.max/f.min)*1000:v;
  rangeStyle(el);
}
function updateCoords(name,arr){
  if(!$(name+'0'))return;
  const parent=$(name+'0').closest('.coord');
  if(parent.contains(document.activeElement)||parent.dataset.dirty)return;
  arr.forEach((x,i)=>$(name+i).value=round(x,8));
}
function refresh(){
  const s=state,name=activeName();
  $('title').textContent=$('smallName').textContent=name;
  $('presetNo').textContent=s.scene?'F'+s.scene:'';
  const pressed=(el,v)=>el.setAttribute('aria-pressed',String(v));
  all('[data-view]').forEach(el=>pressed(el,!s.scene&&+el.dataset.view===s.v));
  all('[data-preset]').forEach(el=>pressed(el,+el.dataset.preset===s.scene));
  if(lastSquare!==(s.twist===0)){
    lastSquare=s.twist===0;
    for(const [k,labels] of [['measure',OrbitColour.measures(lastSquare)],['colourAxis',OrbitColour.axes(lastSquare)]])
      labels.forEach((n,i)=>$(k).options[i].textContent=n);
  }
  for(const [k,f] of fields)reflect(k,f);
  pressed($('twistMode'),s.twistMode);pressed($('viewMode'),!s.twistMode);
  if($('mouseHints').dataset.mode!==String(s.twistMode)){
    $('mouseHints').dataset.mode=String(s.twistMode);
    $('mouseHints').innerHTML=['Pan',s.twistMode?'Steer twist':'Turn',s.twistMode?'Third tangent':'Roll',s.twistMode?'Twist strength':'Zoom'].map((l,i)=>'<span>'+['Left drag','Right drag','Middle drag','Scroll'][i]+'</span><span>'+l+'</span>').join('');
  }
  $('paletteStrip').style.background='linear-gradient(90deg,'+OrbitColour.swatches(s).join(',')+')';
  all('[data-swatch]').forEach(el=>pressed(el,!s.paletteParams&&OrbitColour.palettes[+el.dataset.swatch]===s.palette));
  const custom=[s.measureParams?'measure':'',s.paletteParams?'palette':'',s.axisWeights?'axis':''].filter(Boolean);
  $('randomState').textContent=custom.length?'Custom '+custom.join(' · ')+'. Select a named option to reset.':'';
  $('imageNames').textContent=[imageNames.image,imageNames.depth].filter(Boolean).join(' · ')||'No files selected';
  if(activeTab==='view'){updateCoords('u',Flight.dir(s));updateCoords('hidden',s.hidden);updateCoords('position',Flight.position(s))}
  if(activeTab==='orbit')updateCoords('q',Flight.geometry(s).q0);
  refreshPlay();displayStats();
}
function refreshPlay(){
  const j=journey;if(!j)return;
  const paused=j.playing?j.paused:state.frozen&&reverse<0;
  const pauseLabel=j.playing?(paused?'Resume replay':'Pause replay'):paused?'Resume':'Freeze orbits';
  if($('stop').dataset.mode!==pauseLabel){
    all('.pauseButton').forEach(el=>{
      el.dataset.mode=pauseLabel;el.setAttribute('aria-label',pauseLabel);el.title=pauseLabel+' · Space';
      el.innerHTML=icon(paused?'play':'pause')+(el.id==='stop'?pauseLabel+keycap('Space'):'');
      el.setAttribute('aria-pressed',String(paused));
    });
  }
  $('rev').textContent=reverse>=0?'Stop reverse':'Trace in reverse';
  $('running').textContent=reverse>=0?'Reverse':j.recording?'Recording path':j.filming?'Recording video':j.playing?(j.paused?'Replay paused':'Replaying'):state.animate?'Depth sweep':state.frozen?'Frozen':'Accumulating';
  $('beacon').classList.toggle('hold',state.frozen||j.recording||j.filming);
  $('back').disabled=!j.canBack;$('forward').disabled=!j.canForward;
  const key=JSON.stringify(j.bookmarks.map(b=>b.name));
  if(lastBook!==key){
    lastBook=key;$('bookmarks').replaceChildren();
    if(!j.bookmarks.length){const p=document.createElement('p');p.className='note';p.textContent='No saved views yet.';$('bookmarks').append(p)}
    j.bookmarks.forEach((entry,i)=>{
      const row=document.createElement('div'),go=document.createElement('button'),remove=document.createElement('button');
      row.className='saved';go.textContent=entry.name;go.title=entry.name;
      go.onclick=()=>{j.restore(i);drawer()};
      remove.className='icon';remove.innerHTML=icon('close');remove.title='Remove '+entry.name;remove.setAttribute('aria-label',remove.title);
      remove.onclick=()=>{if(confirm('Remove the bookmark “'+entry.name+'”?'))j.remove(i)};
      row.append(go,remove);$('bookmarks').append(row);
    });
  }
  labelButton('recordPath',j.recording?'End recording':'Record path',j.recording?'stop':'record');
  labelButton('playPath',j.playing&&!j.paused?'Pause':'Play',j.playing&&!j.paused?'pause':'play');
  labelButton('video',j.filming?'Stop video':'Record video',j.filming?'stop':'film');
  $('clock').textContent=(j.recording?'Recording':j.hasReplay?j.time.toFixed(1)+' s /':'No path loaded')+(j.hasReplay||j.recording?' '+j.duration.toFixed(1)+' s':'');
  $('rate').value=String(j.rate);$('seek').max=j.duration||1;$('seek').value=j.time;rangeStyle($('seek'));
  $('seek').disabled=$('playPath').disabled=$('savePath').disabled=$('nativePath').disabled=!j.hasReplay;
  $('stopPath').disabled=!j.playing&&!j.recording;
}
function handleSound(p){
  $('track').textContent=p.source==='off'?'No audio source':(p.source==='mic'?'Microphone':p.name)+' · '+p.note;
  $('level').value=p.level;
  $('listen').disabled=p.source!=='file';$('silence').disabled=p.source==='off';
  labelButton('listen',p.playing||p.source==='off'?'Pause file':'Play file',p.playing||p.source==='off'?'pause':'play');
  if(p.error)status(p.error);
  if(p.mod.some((value,i)=>value!==state.mod[i])){state.mod=p.mod;recolor()}
}
function applyState(next){
  const oldMod=state.mod;
  state=normalize({...basic(),...next,mod:oldMod});
  if(state.domain===4&&!images.image&&!images.depth){
    state.domain=0;status('Load the original seed image in Orbits to restore image sampling.');
  }
  reverse=-1;clearCoords();audio?.configure(state);refresh();scheduleRender();link();
}
function changed(kind='render',user=true){
  normalize(state);
  if(user)journey.changed();
  if(kind==='render')scheduleRender();
  if(kind==='pause')signalPause();
  if(kind==='color')recolor();
  if(kind==='audio')audio.configure(state);
  refresh();if(user)link();
}
function clearCoords(){all('.coord').forEach(e=>delete e.dataset.dirty)}
function usePreset(v,scene){
  const next=basic(v,scene);
  for(const k of ['navVisible','memVisible','hudPage','responsiveness','depth','renderOrder','fine','audioMode','audioColor','audioNotes','audioSpectrum','audioSlop','audioProfile','mod'])next[k]=state[k];
  if(images.image||images.depth)next.domain=4;
  if(scene===1)next.audioColor=false;
  state=next;reverse=-1;clearCoords();audio.configure(state);changed();drawer();
}
function setField(k,value){
  const s=state;
  if(k==='domain'&&value===4&&!images.image&&!images.depth){
    $(k).value=String(s.domain);$('imageInput').click();return;
  }
  if(k==='viewPlane')Flight.setView(s,value);
  else if(k==='axis')Flight.setAxis(s,value);
  else if(k==='offsetDirection')Flight.setOffset(s,value);
  else if(k==='unitMap'||k==='unitSigns'){
    Flight.setUnit(s,k==='unitMap'?value:s.unitMap,k==='unitSigns'?value:s.unitSigns);s.frozen=true;s.animate=false;
  }else if(k==='zoom')Flight.zoom(s,Math.max(.000001,value)/s.zoom);
  else s[k]=value;
  if(k==='measure')s.measureParams=null;
  if(k==='palette')s.paletteParams=null;
  if(k==='colourAxis')s.axisWeights=null;
  if(k==='audioProfile')s.audioSlop=OrbitAudio.slops[value];
  if(((k==='animate'&&s.animate)||k==='z'||k==='sigma')&&s.depthMode===2)s.depthMode=1;
  if((k==='w'||k==='thickness')&&!s.slabMode)s.slabMode=2;
  if(k==='depthMode'&&value===2)s.animate=false;
  if(k==='plane'&&[3,4].includes(s.domain))s.domain=1;
  if(['z','w','x','y','twist','yaw','pitch','roll','axis','zoom'].includes(k))s.animate=false;
  if(k==='axis'&&value===7)$('u0').closest('details').open=true;
  if(k==='offsetDirection'&&value===10)$('q0').closest('details').open=true;
  const kind=noRender.includes(k)?'ui':k.startsWith('audio')?'audio':styleFields.includes(k)?'color':'render';
  if(kind==='render')reverse=-1;
  changed(kind);
}
function listenFields(){
  for(const [k,f] of fields){
    const el=$(k);
    if(f.type==='check')el.onchange=()=>setField(k,el.checked);
    if(f.type==='select')el.onchange=()=>setField(k,k==='palette'?el.value:+el.value);
    if(f.type==='range'){
      const num=$(k+'Val');
      el.oninput=()=>setField(k,f.log?f.min*(f.max/f.min)**(+el.value/1000):+el.value);
      num.onchange=()=>{if(Number.isFinite(num.valueAsNumber))setField(k,num.valueAsNumber);num.value=round(state[k],6)};
      num.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();num.blur()}};
    }
  }
  all('.coord input').forEach(el=>el.oninput=()=>el.closest('.coord').dataset.dirty='true');
  $('rate').onchange=()=>journey.setRate(+$('rate').value);
  $('seek').oninput=()=>journey.seek(+$('seek').value);
}
function bindFiles(){
  const read=(id,use)=>$(id).onchange=async()=>{
    const file=$(id).files[0];$(id).value='';
    if(!file)return;
    try{await use(file)}catch(e){status(e.message||e)}
  };
  for(const k of ['image','depth'])read(k+'Input',async file=>{
    images[k]=await loadOrbitImage(file);imageNames[k]=file.name;
    transferImages();state.domain=4;changed();
  });
  read('audioInput',f=>audio.file(f));
  read('loadFile',f=>journey.load(f));
}


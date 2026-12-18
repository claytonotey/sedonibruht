'use strict';
function keyDown(e){
  const k=e.key.toLowerCase(),s=state;
  if(e.isComposing||e.metaKey||$('help').open)return;
  const target=e.target;
  if(k==='escape'){
    releaseInputs();
    if(!$('shade').hidden)drawer();
    else if(document.body.classList.contains('clean'))perform('clean');
    else if(journey.playing)journey.takeover();
    else if(reverse>=0)perform('reverse');
    else if(target instanceof HTMLElement)target.blur();
    return;
  }
  if(target.closest('input[type=number],input[type=text],textarea,[contenteditable]'))return;
  if(target.closest('select')&&!e.ctrlKey&&!e.altKey&&k.length===1)return;
  if(target.closest('select,input,button,a,summary')&&['enter',' ','arrowup','arrowdown','arrowleft','arrowright','home','end','pageup','pagedown','tab'].includes(k))return;
  if(k==='tab'&&(target!==canvas||e.shiftKey||e.ctrlKey||e.altKey))return;
  shift=e.shiftKey;ctrl=e.ctrlKey;alt=e.altKey;
  const direction=shift?-1:1,amount=fineGain(e);
  const set=(n,v)=>setField(n,v),inc=(n,d)=>set(n,s[n]+d);
  const next=(n,d=direction)=>set(n,cycle(s[n],fields.get(n).labels.length,d));
  const call=a=>perform(a);
  const exposure=sign=>{
    if(journey.playing){
      journey.setRate(clamp(journey.rate*2**sign,.125,8));status('Replay '+journey.rate+'×');
    }else set('exposure',s.exposure*1.2**(sign*amount));
  };
  const bindings={
    ' ':()=>freeze(),'r':()=>shift?call('reset'):set('twistMode',!s.twistMode),
    'tab':()=>{
      const name=cards[cycle(cards.findIndex(([t])=>t===activeTab),cards.length)][0];
      showPanel(name,true);
      document.querySelector('[data-tab="'+name+'"]').focus({preventScroll:true});
    },
    'backslash':()=>call('clean'),'?':()=>call('keys'),'h':()=>set('navVisible',!s.navVisible),
    'm':()=>set('memVisible',!s.memVisible),'i':()=>next('hudPage',1),
    'f9':()=>set('animate',!s.animate),'f10':()=>set('depthMode',s.depthMode===0?1:0),
    'f11':()=>call('fullscreen'),'f12':()=>call('png'),
    'pageup':()=>inc('responsiveness',.1*amount),'pagedown':()=>inc('responsiveness',-.1*amount),
    '1':()=>shift?inc('depthMix',-.1):inc('imageLevel',-1),'2':()=>shift?inc('depthMix',.1):inc('imageLevel',1),
    '3':()=>next('plane'),'4':()=>next('offsetDirection'),'5':()=>next('viewPlane'),
    '6':()=>next('slabMode'),'7':()=>next('radiusIndex'),
    '8':()=>{const n=images.image||images.depth?5:4;set('domain',cycle(s.domain,n,direction))},
    '9':()=>inc('qReal',-.05*amount),'0':()=>inc('qReal',.05*amount),
    'j':()=>inc('z',-.08*amount),'l':()=>inc('z',.08*amount),
    'arrowup':()=>inc('z',.08*amount),'arrowdown':()=>inc('z',-.08*amount),
    'arrowleft':()=>inc('w',-.08*amount),'arrowright':()=>inc('w',.08*amount),
    ';':()=>set('speed',s.speed/1.3**amount),"'":()=>set('speed',s.speed*1.3**amount),
    'z':()=>set('sigma',s.sigma/1.25**amount),'x':()=>set('sigma',s.sigma*1.25**amount),
    'c':()=>set('thickness',s.thickness/1.25**amount),'v':()=>set('thickness',s.thickness*1.25**amount),
    'k':()=>call('commit'),'enter':()=>call('commit'),'end':()=>call('focus'),'home':()=>call('home'),
    'o':()=>shift?set('gate',!s.gate):call('home'),
    't':()=>next('measure'),'y':()=>set('palette',OrbitColour.palettes[cycle(OrbitColour.palettes.indexOf(s.palette),OrbitColour.palettes.length,direction)]),
    'u':()=>next('colourAxis'),'p':()=>next('mode'),'f':()=>next('knob'),
    '-':()=>exposure(-1),'=':()=>exposure(1),'+':()=>exposure(1),
    'g':()=>set('audioSpectrum',!s.audioSpectrum),'b':()=>set('audioNotes',!s.audioNotes),
    'n':()=>next('audioMode'),',':()=>inc('audioSlop',-.15*amount),'.':()=>inc('audioSlop',.15*amount),
    '`':()=>next('bank')
  };
  const control={
    d:()=>call(shift?'record':'bookmark'),s:()=>call('png'),r:()=>call('reverse'),
    g:()=>set('audioColor',!s.audioColor),b:()=>next('renderOrder'),
    t:()=>call('randomMeasure'),y:()=>call('randomPalette'),u:()=>call('randomAxis'),
    p:()=>set('depthMode',s.depthMode===2?1:2),'`':()=>set(alt?'unitSigns':'unitMap',alt?cycle(s.unitSigns,16,direction):cycle(s.unitMap,168,direction))
  };
  let key=({Backquote:'`',Backslash:'backslash',Semicolon:';',Quote:"'",BracketLeft:'[',BracketRight:']',Comma:',',Period:'.',Minus:'-',Equal:'='})[e.code]||k;
  if(/^Digit[0-9]$/.test(e.code))key=e.code.slice(-1);
  let action;
  if(ctrl){
    if(!alt&&/^[1-4]$/.test(key))action=()=>set('bank',+key-1);
    else if(!alt||key==='`')action=control[key];
  }else if(alt){
    if(/^[1-6]$/.test(key))action=()=>showPanel(cards[+key-1][0],true);
    else if(key==='enter')action=()=>call('fullscreen');
    else if(key==='9'||key==='0')action=()=>inc('qImag',(key==='0'?1:-1)*.05*amount);
  }else if(/^f[1-8]$/.test(k)){
    const p=+k.slice(1);action=()=>shift&&p>=5?set('audioProfile',p-5):usePreset(-1,p);
  }else action=bindings[key];
  if((key==='['||key===']')&&!ctrl){
    const sign=key===']'?1:-1,knob=['hue','contrast','time'][s.knob],step=sign*(shift?1:16);
    action=()=>alt?inc('twist',sign*2*amount):set(knob,knob==='hue'?cycle(s.hue,256,step):s[knob]+step);
  }
  if(!action&&/^[wasdqe]$/.test(k)&&!ctrl&&!alt)action=()=>startFlight(k);
  if(!action)return;
  e.preventDefault();
  if(e.repeat&&!['arrowleft','arrowright','arrowup','arrowdown','[',']','-','=','+','j','l','z','x','c','v','9','0',';',"'"].includes(key))return;
  action();
}
function startApp(){
  makePanels();
  journey=new OrbitJourney({getState:()=>state,applyState,status,onChange:refreshPlay});
  audio=new OrbitAudio($('scope'),handleSound);
  audio.configure(state);audio.publish();
  bindUI();listenFields();bindFiles();bindCanvas();
  document.addEventListener('keydown',keyDown);
  document.addEventListener('keyup',e=>{
    shift=e.shiftKey;alt=e.altKey;ctrl=e.ctrlKey;
    if(held.delete(e.key.toLowerCase()))refreshKeys();
  });
  fromHash();showPanel('view');initRenderer();
  liveFrame=performance.now();tickHandle=setInterval(()=>motionTick(performance.now()),1000/HZ);
}
startApp();

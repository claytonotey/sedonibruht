'use strict';
// Shared UI primitives. Arguments are static labels and local key bindings.
// File names, messages, device strings and bookmark names use textContent.
const symbols={
  pause:'M8 6v12M16 6v12',play:'M7 4v16l13-8z',bookmark:'M6 4h12v17l-6-4-6 4z',
  grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  audio:'M3 10v4m4-8v12m5-16v20m5-16v12m4-8v4',
  settings:'M3 7h5m5 0h8M3 17h10m5 0h3M8 7a2.5 2.5 0 1 0 5 0 2.5 2.5 0 1 0-5 0M13 17a2.5 2.5 0 1 0 5 0 2.5 2.5 0 1 0-5 0',
  eye:'M2 12Q12-4 22 12Q12 28 2 12ZM8.5 12a3.5 3.5 0 1 0 7 0 3.5 3.5 0 1 0-7 0',
  orbit:'M9.5 12a2.5 2.5 0 1 0 5 0 2.5 2.5 0 1 0-5 0M3 17C-1 10 17 0 21 7s-14 17-18 10ZM3 7c-4 7 14 17 18 10S7 0 3 7Z',
  palette:'M12 3a9 9 0 1 0 0 18c5 0-2-7 5-7s4-11-5-11ZM7 12v.1m2-4v.1m5-.6v.1m3.5 2.4v.1',
  film:'M3 5h18v14H3zM7 5v14M17 5v14M3 10h4m-4 4h4m10 0h4m-4-4h4',
  download:'M4 16v4h16v-4M12 3v12m-5-5 5 5 5-5',upload:'M4 16v4h16v-4M12 15V3m-5 5 5-5 5 5',
  keyboard:'M2 5h20v14H2zM5 9h.2m3.4 0h.2m3.4 0h.2m3.4 0h.2M19 9h.2M5 12h.2m3.4 0h.2m3.4 0h.2m3.4 0h.2M19 12h.2M8 15h8',
  close:'M5 5l14 14M19 5 5 19',back:'M20 12H4m7-7-7 7 7 7',
  undo:'M9 5l-6 6 6 6M3 11h10q7 0 7 8',redo:'M15 5l6 6-6 6m6-6H11q-7 0-7 8',
  reset:'M4 5v6h6M4 11a8 8 0 1 1 1 5',expand:'M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6',
  collapse:'M3 4h18v16H3zM15 4v16M8 9l3 3-3 3',
  info:'M3 12a9 9 0 1 0 18 0 9 9 0 1 0-18 0M12 11v5m0-9v.5',
  home:'M3 10l9-7 9 7M5 9v11h14V9m-9 11v-6h4v6',
  target:'M5 12a7 7 0 1 0 14 0 7 7 0 1 0-14 0M12 2v6m0 8v6M2 12h6m8 0h6',
  shuffle:'M3 6h4l10 12h4m-4-4 4 4-4 4M3 18h4l3-4m4-5 3-3h4m-4-4 4 4-4 4',
  mic:'M9 5a3 3 0 0 1 6 0v6a3 3 0 0 1-6 0ZM5 10v1a7 7 0 0 0 14 0v-1m-7 8v4m-4 0h8',
  record:'M3 12a9 9 0 1 0 18 0 9 9 0 1 0-18 0M9 12a3 3 0 1 0 6 0 3 3 0 1 0-6 0',
  stop:'M6 6h12v12H6z',link:'M10 13a5 5 0 0 0 7 0l4-4a5 5 0 0 0-7-7l-2 2m2 7a5 5 0 0 0-7 0l-4 4a5 5 0 0 0 7 7l2-2',
  plus:'M12 4v16M4 12h16',minus:'M4 12h16'
};
const icon=n=>'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+symbols[n]+'"/></svg>';
const keycap=k=>k?'<kbd>'+k+'</kbd>':'';
const cards=[['view','View','eye'],['orbit','Orbits','orbit'],['color','Color','palette'],['sound','Audio','audio'],['studio','Studio','film'],['system','System','settings']];
const colourLabels=['Lagoon','Iris','Ember · web','Silver · web','Silver','Aurora','Ember','Abyss','Ice fire','Spectrum'];
const fields=new Map();
function makePanels(){
  const btn=(act,label,ic='',hint='',id='')=>'<button data-act="'+act+'" '+(id?'id="'+id+'"':'')+(hint?' title="'+hint+'"':'')+'>'+(ic?icon(ic):'')+label+'</button>';
  const section=(title,body,k='')=>'<section><div class="sectionline"><h3>'+title+'</h3>'+keycap(k)+'</div>'+body+'</section>';
  const fold=(title,body)=>'<details class="fold"><summary>'+title+'</summary><div class="grid">'+body+'</div></details>';
  const note=s=>'<p class="note">'+s+'</p>';
  const pair=(a,b)=>'<div class="pair">'+a+b+'</div>';
  const select=(name,label,labels,hint='',values=null)=>{
    fields.set(name,{type:'select',labels,values});
    return '<div class="field"><div class="spread"><label for="'+name+'">'+label+'</label>'+keycap(hint)+'</div><select id="'+name+'">'+labels.map((s,i)=>'<option value="'+(values?values[i]:i)+'">'+s+'</option>').join('')+'</select></div>'
  };
  const range=(name,label,min,max,step,hint='',unit='',log=false)=>{
    fields.set(name,{type:'range',min,max,step,unit,log});
    const limits=Flight.bounds[name]||[min,max];
    return '<div><div class="rail"><label for="'+name+'">'+label+'</label>'+keycap(hint)+'<input id="'+name+'Val" type="number" aria-label="'+label+' value" min="'+limits[0]+'" max="'+limits[1]+'" step="any">'+(unit?'<small>'+unit+'</small>':'')+'</div><input id="'+name+'" type="range" min="'+(log?0:min)+'" max="'+(log?1000:max)+'" step="'+(log?1:step)+'"></div>'
  };
  const toggle=(name,label,hint='')=>{
    fields.set(name,{type:'check'});
    return '<label class="switch">'+label+keycap(hint)+'<input type="checkbox" id="'+name+'"></label>'
  };
  const legend=rows=>'<div class="legend">'+rows.map(([a,b])=>'<span>'+a+'</span><span>'+b+'</span>').join('')+'</div>';
  const coord=(key,labels)=>'<div class="coord">'+labels.map((l,i)=>'<label>'+l+'<input aria-label="'+key+' '+l+'" type="number" step="any" id="'+key+i+'"></label>').join('')+'</div>';
  const arr=Flight.names;
  const choices=(n)=>Array.from({length:n},(_,i)=>i);
  const pad='<div class="pad">'+[['q','Down'],['w','Forward'],['e','Up'],['a','Left'],['s','Back'],['d','Right']].map(([k,l])=>'<button data-flight="'+k+'"><b>'+k.toUpperCase()+'</b>'+l+'</button>').join('')+'</div>';
  const studio=
    section('Bookmarks','<input id="markName" aria-label="Bookmark name" placeholder="Name this view" type="text" maxlength="64">'+pair(btn('bookmark','Bookmark','bookmark','Ctrl D'),btn('copy','Copy link','link'))+'<div id="bookmarks"></div>','Ctrl D')+
    section('View files',pair(btn('saveView','Export view','download'),btn('load','Import','upload'))+note('Open a browser view or tour, or a desktop .params or .replay file. Local image and audio files stay separate.'))+
    section('Navigation replay',btn('record','Record path','record','','recordPath')+'<div id="clock" class="note"></div><input id="seek" aria-label="Replay position" type="range" min="0" max="1" step=".01" value="0">'+pair(btn('play','Play','play','','playPath'),btn('takeover','Stop','stop','','stopPath'))+
      '<label class="spread">Playback speed<select id="rate" style="width:auto">'+[.125,.25,.5,1,2,4,8].map(v=>'<option value="'+v+'">'+v+'×</option>').join('')+'</select></label>'+btn('saveReplay','Export path','download','','savePath'),'Ctrl ⇧ D')+
    section('Capture',pair(btn('png','Save PNG','download','Ctrl S'),btn('video','Record video','film','','video'))+note('Video records the square image without sound, panels or overlays. Stop to save the file.'))+
    section('Desktop export',pair(btn('nativeView','Save .params'),btn('nativePath','Save .replay','','','nativePath'))+note('Web palettes use their nearest desktop equivalents. Use browser files for image sampling.'));
  const sound=
    section('Input',pair(btn('mic','Microphone','mic'),btn('soundFile','Audio file','upload'))+'<div id="track" class="note">No audio source</div>'+
      '<progress id="level" max="1" value="0" aria-label="Sound level"></progress>'+pair(btn('listen','Pause file','pause','','listen'),btn('silence','Stop','stop','','silence'))+note('Microphone input stays local and is never played through the speakers.'))+
    section('Analysis',select('audioProfile','Profile',OrbitAudio.profiles,'⇧ F5–F8')+range('audioSlop','Pitch tolerance',0,3.5,.05,', .')+
      toggle('audioSpectrum','Spectrogram','G')+toggle('audioNotes','Note labels','B'))+
    section('Color response',toggle('audioColor','Audio color','Ctrl G')+select('audioMode','Mapping',OrbitAudio.modes,'N')+note('Choose a file or enable the microphone to begin analysis.'));
  const system=
    section('Renderer','<div class="field"><label for="device">Backend</label><select id="device"><option value="auto">Auto · WebGPU first</option><option value="cpu">CPU worker</option></select></div>'+
      '<div id="hardware"></div>'+legend([['Render grid','900 × 900'],['Target rate','20 Hz']])+
      range('responsiveness','Responsiveness',0,1,.05,'PgUp / Dn')+
      select('renderOrder','Orbit order',['Relevant','Recent','Newest','Oldest'],'Ctrl B')+
      note('Every device renders the same square. Work per frame and actual frame rate depend on the device.'))+
    section('Readouts',toggle('navVisible','Navigation HUD','H')+toggle('memVisible','Memory HUD','M')+
      select('hudPage','HUD detail',['Position','Orientation','Orbit settings'],'I')+
      '<div class="note" id="stats"></div>')+
    section('WebGPU checks',btn('checks','Test five kernels','','','test')+pair(btn('retry','Retry WebGPU','','','retry'),btn('capture','Galaxy file','','','replay'))+
      '<div id="report" role="status"></div>')+
    section('Sedonibruht',pair(btn('about','About','info'),btn('keys','Shortcuts','keyboard'))+'<a id="source" download="sedonibruht-2.1.9.cpp" hidden>Desktop source · 2.1.9</a>');
  const orbit=
    section('Sampling',select('plane','Parameter plane',arr.planes,'3')+select('domain','Seed domain',['Rectangle','Disk','Classic disk','Camera potential','Image'],'8')+
      pair(select('depth','Orbit steps',[84,128,256,512]),select('radiusIndex','Radius',[2,4,8],'7'))+
      btn('reverse','Trace in reverse','undo','Ctrl R','rev'))+
    section('Initial point · q₀',select('offsetDirection','Direction',arr.offsets,'4')+range('qReal','Real part',-3,3,.01,'9 0')+range('qImag','Imaginary length',0,3,.01,'Alt 9 0')+
      pair(btn('commit','Set from view','','K or Enter'),btn('focus','Focus q₀','target','End')))+
    fold('All 16 coordinates',coord('q',choices(16).map(i=>i?'e'+i:'Real'))+pair(btn('setq','Apply q₀'),btn('zeroq','Zero q₀')))+
    section('Depth',select('depthMode','Depth filter',['Hard slice','Soft slice','All depths'],'F10 / Ctrl P')+
      range('z','Depth 1',-4,4,.01,'J L')+range('w','Depth 2',-4,4,.01,'← →')+range('sigma','Slice width',.004,2,.001,'Z X','',true)+
      select('slabMode','Slab',['Off','Hard','Soft'],'6')+range('thickness','Thickness',.005,5,.001,'C V','',true)+
      toggle('animate','Sweep depth','F9')+range('speed','Sweep speed',.02,5,.01,"; ’",'',true))+
    section('Image seeding',pair(btn('image','Seed image','upload'),btn('depthMap','Depth map','upload'))+'<div id="imageNames" class="note">No files selected</div>'+
      range('imageLevel','Depth level',0,9,1,'1 2')+range('depthMix','Depth mix',0,1,.01,'⇧ 1 2')+
      toggle('invertDepth','Invert depth')+toggle('useSobel','Use image edges')+btn('clearImage','Clear images'));
  const color=
    section('Palette', '<div id="paletteStrip"></div>'+select('palette','Colors',colourLabels,'Y',OrbitColour.palettes)+
      '<div class="paletteRow">'+colourLabels.map((l,i)=>'<button aria-label="'+l+' palette" title="'+l+'" data-swatch="'+i+'" style="background:linear-gradient(115deg,'+OrbitColour.swatches({...OrbitColour.defaults(),palette:OrbitColour.palettes[i]}).join(',')+')"></button>').join('')+'</div>'+
      select('measure','Measure',OrbitColour.measures(),'T')+select('colourAxis','Color axis',OrbitColour.axes(),'U')+
      select('mode','Shading',OrbitColour.modes,'P')+range('exposure','Exposure',.03,32,.01,'− +','×',true)+toggle('gate','Octave gate','⇧ O')+range('octave','Gate center',0,1,.01)+toggle('classicTone','Classic tone curve'))+
    section('Fine adjustments',select('knob','Active knob',OrbitColour.knobs,'F')+range('hue','Hue',0,255,1)+range('contrast','Contrast',0,255,1)+range('time','Time',0,255,1)+note('Use [ and ] for the active knob. Hold Shift for single steps.'))+
    section('Randomize','<div class="pair">'+btn('randomPalette','Palette','shuffle','Ctrl Y')+btn('randomAxis','Axis','shuffle','Ctrl U')+'</div>'+btn('randomMeasure','Measure','shuffle','Ctrl T')+'<div class="note" id="randomState"></div>');
  const view=section('Pointer','<div class="segments"><button data-act="viewMode" id="viewMode">'+icon('eye')+'View</button><button data-act="twistMode" id="twistMode">'+icon('orbit')+'Twist</button></div><div id="mouseHints" class="legend"></div>','R')+
    section('Camera',range('zoom','Zoom',.08,30,.01,'','×',true)+range('yaw','Yaw',-180,180,.1,'','°')+
      range('pitch','Pitch',-180,180,.1,'','°')+range('roll','Roll',-180,180,.1,'','°')+pair(btn('home','Home','home','O'),btn('focus','Focus q₀','target','End')))+
    section('Twist',range('twist','Strength',0,90,.1,'Alt [ ]','°')+select('axis','Direction',arr.axes))+
    fold('Custom twist direction',coord('u',['e₁','e₈','e₉','e₁₀'])+btn('setdir','Apply direction')+
      pair(btn('steerL','Tilt left'),btn('steerR','Tilt right'))+pair(btn('steerU','Tilt up'),btn('steerD','Tilt down'))+pair(btn('steerZ','Tilt inward'),btn('steerZ2','Tilt outward')))+
    section('Flight',pad+toggle('fine','Fine motion · 1/50','Shift')+select('bank','Navigation bank',arr.banks,'`')+select('slot','Axis pair',['Primary','Ctrl','Alt','Ctrl + Alt'])+
      select('viewPlane','Screen plane',arr.views,'5'))+
    fold('Hidden coordinates',range('x','Horizontal center',-2,2,.001)+range('y','Vertical center',-2,2,.001)+coord('hidden',choices(12).map(i=>'D'+(i+3)))+btn('sethidden','Apply coordinates'))+
    fold('Camera position',coord('position',choices(16).map(i=>i?'e'+i:'Real'))+btn('setPosition','Move to coordinates'))+
    fold('Signed unit maps',range('unitMap','Map',0,167,1,'Ctrl `')+range('unitSigns','Signs',0,15,1,'Ctrl Alt `')+note('Changing maps freezes the current population.'));
  const panels={view,orbit,color,sound,studio,system};
  $('settings').innerHTML=cards.map(([id,name])=>'<div id="panel-'+id+'" aria-label="'+name+'" hidden>'+panels[id]+'</div>').join('');
  $('tabs').innerHTML=cards.map(([id,name,ic])=>'<button data-tab="'+id+'" aria-controls="panel-'+id+'">'+icon(ic)+name+'</button>').join('');
  $('tiles').innerHTML=legacy.map(({name},i)=>'<button data-view="'+i+'"><img alt="" draggable="false" src="'+sceneImages[i]+'">'+name+'</button>').join('');
  $('presets').innerHTML=arr.scenes.map((name,i)=>'<button data-preset="'+(i+1)+'">'+name+keycap('F'+(i+1))+'</button>').join('');
  document.querySelectorAll('[data-icon]').forEach(b=>b.insertAdjacentHTML('afterbegin',icon(b.dataset.icon)));
}


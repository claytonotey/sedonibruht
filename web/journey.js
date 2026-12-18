// Sedonibruht Web 2.0.0. No network calls. View snapshots contain only
// parameter values, never image pixels, audio, device handles or file paths.
'use strict';
const OrbitJourney=(()=>{
  const markKey='sedonibruht.web.bookmarks.2',format='sedonibruht-web',version=1;
  const fileLimit=32*1024*1024, frameLimit=12000, snapshotLimit=1024*1024;
  const encoder=new TextEncoder(),decoder=new TextDecoder('utf-8',{fatal:true});
  const requireValue=(condition,msg='Invalid view file')=>{if(!condition)throw new Error(msg)};
  const plain=obj=>typeof obj==='object'&&obj!==null&&!Array.isArray(obj);
  const clone=obj=>JSON.parse(JSON.stringify(obj));
  const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
  const now=()=>performance.now()/1000;
  const stamp=()=>new Date().toISOString().replace(/[:.]/g,'-');
  const vectors={freeQ:16,qDir:4,hidden:12,origin:16,measureParams:4,paletteParams:8,axisWeights:5};
  const matrices={axes:[16,16],tangent:[3,4]};
  const validVector=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(x=>Number.isFinite(x)&&Math.abs(x)<=1e12);
  const palettes=['lagoon','iris','ember','silver','Silver','Aurora','Ember','Abyss','Ice fire','Spectrum'];
  const profiles=['Speech','Tonal music','Percussive music','Bass / subsonic'];
  const indices={v:[-1,3],depth:[0,3],domain:[0,4],radiusIndex:[0,2],imageLevel:[0,9],
    renderOrder:[0,3],hue:[0,255],contrast:[0,255],time:[0,255],measure:[0,11],
    colourAxis:[0,4],mode:[0,4],knob:[0,2],audioMode:[0,7],audioProfile:[0,3],hudPage:[0,2]};
  const ranges={speed:[.02,5],audioSlop:[0,100],depthMix:[0,1],responsiveness:[0,1],octave:[0,1],exposure:[1e-15,1e15]};
  function checkLimits(s){
    for(const [key,[min,max]] of Object.entries(indices))
      if(Object.hasOwn(s,key))requireValue(Number.isInteger(s[key])&&s[key]>=min&&s[key]<=max,'Invalid '+key+' choice');
    for(const [key,[min,max]] of Object.entries(ranges))
      if(Object.hasOwn(s,key))requireValue(Number.isFinite(s[key])&&s[key]>=min&&s[key]<=max,'Invalid '+key+' value');
    const recipe=(arr,lo,hi)=>arr.every((v,i)=>lo[i]<=v&&v<=hi[i]);
    if(s.measureParams)requireValue(validVector(s.measureParams,4)&&
      recipe(s.measureParams,[.65,-.8,-.6,-1.5],[1.25,1,.9,1.5]),'Invalid measure coefficients');
    if(s.paletteParams)requireValue(validVector(s.paletteParams,8)&&s.paletteParams[5]>=s.paletteParams[4]+.2&&
      recipe(s.paletteParams,[0,-.65,0,0,.08,.35,.5,-.75],[1,.65,1,1,.65,.99,2,.75]),'Invalid palette coefficients');
    if(s.axisWeights){
      const length=s.axisWeights.reduce((n,v)=>n+Math.abs(v),0);
      requireValue(validVector(s.axisWeights,5)&&length>=1e-12&&length<=1+1e-10,'Invalid axis weights');
    }
  }
  function sanitize(data,model){
    requireValue(plain(data)&&Object.keys(data).length<=200);
    const result=clone(model);
    let valid=0;
    for(const k of Object.keys(model)){
      if(!Object.hasOwn(data,k)||['constructor','prototype','__proto__'].includes(k))continue;
      const v=data[k],t=typeof model[k];
      if(Object.hasOwn(vectors,k)){
        requireValue((v===null&&k!=='hidden')||validVector(v,vectors[k]),'Invalid '+k+' vector');
      }else if(Object.hasOwn(matrices,k)){
        const [m,n]=matrices[k];
        requireValue(v===null||(Array.isArray(v)&&v.length===m&&v.every(row=>validVector(row,n))),'Invalid '+k+' matrix');
      }else if(k==='palette')requireValue(palettes.includes(v),'Unknown palette');
      else if(t==='number')requireValue(Number.isFinite(v)&&Math.abs(v)<=1e15,'Invalid '+k);
      else if(t==='boolean')requireValue(typeof v==='boolean','Invalid '+k);
      else if(t==='string')requireValue(typeof v==='string'&&/^[A-Za-z0-9 _.+-]{1,64}$/.test(v),'Invalid '+k);
      else continue;
      result[k]=v;
      valid++;
    }
    requireValue(valid>0,'No supported view parameters');
    checkLimits(result);
    if(typeof Flight!=='undefined')Flight.sanitize(result);
    return result;
  }
  function nativeView(d){
    requireValue(/^2\.(?:0|1)\.\d+$/.test(d.version),'Unsupported desktop version');
    requireValue(typeof Flight!=='undefined'&&typeof Flight.fromNative==='function','Desktop mapping unavailable');
    const v=Flight.fromNative(d);
    v.v=-1;
    const map=(k,n)=>{if(Object.hasOwn(d,n))v[k]=d[n]};
    for(const k of ['exposure','hue','contrast','time','measure','mode','gate','classicTone'])map(k,'display.'+k);
    for(const k of ['frozen','animate','movieForward','navVisible','memVisible','audioColor','audioSpectrum',
                    'audioNotes','audioMode','speed','audioSlop'])map(k,'session.'+k);
    for(const k of ['domain','responsiveness','invertDepth','useSobel'])map(k,'options.'+k);
    map('knob','session.colorKnob');map('twistMode','navigation.twist');map('colourAxis','display.axis');
    map('imageLevel','options.image_level');map('depthMix','options.image_depth_mix');
    map('radiusIndex','parameters.radiusIndex');map('renderOrder','options.render_order');
    const profile=profiles.indexOf(d['session.audioProfile']);
    if(profile>=0)v.audioProfile=profile;
    const palette=d['display.palette'];
    requireValue(Number.isInteger(palette)&&palette>=0&&palette<6,'Unsupported desktop palette');
    v.palette=palettes[4+palette];
    v.measureParams=d['display.customMeasure']?d['display.measure_params']:null;
    v.paletteParams=d['display.customPalette']?d['display.palette_params']:null;
    v.axisWeights=d['display.customAxis']?d['display.axis_weights']:null;
    const steps=d['options.maxIter'];
    v.depth=steps<=84?0:steps<=128?1:steps<=256?2:3;
    return v;
  }

  // Desktop replay v2 and journal v1/v2 use byte lengths, even for Unicode
  // paths. Hash the fully reconstructed record before parsing any fields.
  class Reader{
    constructor(bytes){this.data=bytes;this.i=0}
    get done(){return this.i===this.data.length}
    take(n){
      requireValue(Number.isSafeInteger(n)&&n>=0&&this.i+n<=this.data.length,'Truncated desktop record');
      this.i+=n;return this.data.subarray(this.i-n,this.i);
    }
    line(){
      const e=this.data.indexOf(10,this.i);
      requireValue(e>=this.i&&e-this.i<8192,'Invalid desktop header');
      const bytes=this.take(e-this.i+1);
      return decoder.decode(bytes.subarray(0,bytes.length-1));
    }
  }
  // Unsigned FNV-1a 64 using two 32-bit limbs. 1099511628211 = 2^40 + 435.
  function checksum(seq,t,event,payload){
    let lo=0x84222325,hi=0xcbf29ce4;
    for(const bytes of [encoder.encode(seq+':'+t+':'+event.length+':'),event,payload]){
      for(let i=0;i<bytes.length;i++){
        lo=(lo^bytes[i])>>>0;
        const p=lo*435;
        hi=(hi*435+(lo<<8)+Math.floor(p/4294967296))>>>0;
        lo=p>>>0;
      }
    }
    return hi.toString(16).padStart(8,'0')+lo.toString(16).padStart(8,'0');
  }
  function expand(previous,body,total){
    const r=new Reader(body), rows=[];
    for(let i=0;i<previous.length;){
      const end=previous.indexOf(10,i);
      requireValue(end>=i&&rows.length<1024,'Invalid desktop rows');
      rows.push(previous.subarray(i,end+1));i=end+1;
    }
    requireValue(r.line()==='DELTA 1 '+rows.length,'Wrong desktop delta base');
    let last=-1;
    for(;;){
      const line=r.line();if(line==='END_DELTA')break;
      const m=/^(\d+) (\d+)$/.exec(line);
      requireValue(m&&+m[1]>last&&+m[1]<rows.length&&+m[2]>0,'Invalid desktop delta index');
      const row=r.take(+m[2]);
      requireValue(row.indexOf(10)===row.length-1,'Invalid desktop delta line');
      rows[last=+m[1]]=row;
    }
    requireValue(r.done&&rows.reduce((s,b)=>s+b.length,0)===total,'Invalid desktop delta size');
    const out=new Uint8Array(total);
    let i=0;
    for(const row of rows){out.set(row,i);i+=row.length}
    return out;
  }
  function parseSnapshot(bytes){
    requireValue(bytes.length<=snapshotLimit,'Desktop view exceeds 1 MiB');
    const lines=decoder.decode(bytes).split('\n');
    const n=lines.length-3;
    requireValue(n>0&&n<=1020&&lines[0]==='SEDONIBRUHT_SNAPSHOT 1 '+n&&
      lines[n+1]==='END_SNAPSHOT'&&!lines[n+2],'Invalid desktop snapshot');
    const fields=Object.create(null);
    for(let j=1;j<=n;j++){
      const line=lines[j];
      requireValue(line.length<65536,'Long desktop field');
      const m=/^([sbiudv]) "([A-Za-z0-9_:.-]{1,128})" "((?:[^"\\\x00-\x1f\x7f]|\\(?:[nrt"\\]|x[0-9a-fA-F]{2}))*)"$/.exec(line);
      requireValue(m&&!Object.hasOwn(fields,m[2]),'Invalid desktop field');
      const [,type,key,value]=m;
      let x;
      if(type==='s'){
        // Never use local paths named in a file.
        x=key==='version'||key==='session.audioProfile'?value:'';
      }else if(type==='b'){
        requireValue(value==='0'||value==='1');x=value==='1';
      }else if(type==='v'){
        const parts=value.split(' ');
        requireValue(parts.length<=257&&parts[0]===String(parts.length-1));
        x=parts.slice(1).map(real);
      }else{
        if(type!=='d')requireValue((type==='u'?/^\d+$/:/^-?\d+$/).test(value));
        x=real(value);
      }
      fields[key]=x;
    }
    return nativeView(fields);
  }
  function real(s){
    requireValue(/^-?(?:\d+\.?\d*|\.\d+)(?:[Ee][-+]?\d+)?$/.test(s)&&Number.isFinite(+s),'Invalid desktop number');
    return +s;
  }
  function desktop(bytes,model){
    const r=new Reader(bytes),frames=[];
    let header=r.line();
    if(header.startsWith('SEDONIBRUHT_SNAPSHOT '))return [[0,sanitize(parseSnapshot(bytes),model)]];
    const stream=header==='SEDONIBRUHT_REPLAY 2',relative=stream||header==='SEDONIBRUHT_REPLAY 1';
    if(relative&&!stream)header=r.line();
    let count=0,bookmarks=false,hasDelta=stream;
    if(!stream){
      requireValue(/^SEDONIBRUHT_NAVIGATION (1 (HISTORY|BOOKMARKS)|2 HISTORY)$/.test(header),'Unsupported desktop file');
      hasDelta=header==='SEDONIBRUHT_NAVIGATION 2 HISTORY';bookmarks=header.endsWith('BOOKMARKS');
      const limit=/^LIMIT (\d+)$/.exec(r.line()),declared=/^COUNT (\d+)$/.exec(r.line());
      requireValue(limit&&declared&&(count=+declared[1])>=1&&count<=frameLimit&&
        (bookmarks?!relative&&+limit[1]===0:count<=+limit[1]),'Invalid desktop record count');
    }
    let lastSeq=0,lastTime=0,elapsed=0,expanded=0,prev=null;
    for(;;){
      const line=r.line();
      if(stream&&line==='END_REPLAY '+lastSeq+' '+lastTime)break;
      if(!stream&&line==='END_NAVIGATION'&&frames.length===count)break;
      const m=/^RECORD (\d+) (-?\d+) (\d+) (\d+) ([a-fA-F0-9]{16})(?: ([FD]) (\d+))?$/.exec(line);
      requireValue(m&&!!m[6]===hasDelta&&frames.length<frameLimit,'Invalid desktop record');
      const seq=+m[1],t=+m[2],eventLength=+m[3],length=+m[4],stored=hasDelta?+m[7]:length;
      requireValue(Number.isSafeInteger(seq)&&seq>lastSeq&&Number.isSafeInteger(t)&&
        (!stream||seq===lastSeq+1)&&(!relative||(lastSeq?t>=lastTime:t===0))&&
        eventLength<=4096&&length<=snapshotLimit&&stored<=snapshotLimit&&
        (m[6]==='D'?prev:stored===length),'Invalid desktop record bounds');
      expanded+=length;requireValue(expanded<=64*1024*1024,'Expanded desktop replay exceeds 64 MiB');
      const event=r.take(eventLength);
      requireValue(r.take(1)[0]===10);
      const raw=r.take(stored),payload=m[6]==='D'?expand(prev,raw,length):raw;
      requireValue(r.line()==='END_RECORD'&&checksum(seq,t,event,payload)===m[5].toLowerCase(),'Invalid desktop checksum');
      if(relative)elapsed=t;
      else if(lastSeq&&!['start','restore','replay-start'].includes(decoder.decode(event)))elapsed+=Math.max(0,t-lastTime);
      const view=sanitize(parseSnapshot(payload),model);
      frames.push([elapsed/1e6,view]);
      prev=payload;lastSeq=seq;lastTime=t;
    }
    requireValue(r.done&&frames.length,'Missing or trailing desktop data');
    // A desktop bookmarks file opens at its last saved view, just like --restore.
    return bookmarks?[[0,frames.at(-1)[1]]]:frames;
  }

  // Native 2.1.9 files are text with byte counts and a checksum per state.
  // Use a full FP32 dimension-16 kernel. The desktop reconstructs its own
  // transverse navigation bases and recomputes growth bounds on restore.
  function nativeSnapshot(input){
    const s=Flight.sanitize({...input}),g=Flight.geometry(s);
    checkLimits(s);
    requireValue(s.domain!==4,'Image views need their local source. Use web JSON for this view.');
    if(!s.tangent)Flight.setAxis(s,s.axis,s.qDir);
    const dir=Flight.dir(s);
    const dot=(a,b)=>a.reduce((t,x,i)=>t+x*b[i],0);
    const rows=[];
    const write=(type,k,v)=>{
      requireValue(typeof v==='string'&&/^[ -~]*$/.test(v)&&!/[\\"]/.test(v),'Invalid native field '+k);
      rows.push(type+' "'+k+'" "'+v+'"\n');
    };
    const fields=(prefix,type,object)=>{
      for(const [key,v] of Object.entries(object)){
        let val;
        if(type==='b')val=v?'1':'0';
        else if(type==='s')val=v;
        else if(type==='v'){
          requireValue(Array.isArray(v)&&v.every(Number.isFinite),'Invalid native vector '+key);
          val=v.length+' '+v.join(' ');
        }else{
          requireValue(Number.isFinite(v)&&(type==='d'||Number.isSafeInteger(v)),'Invalid native number '+key);
          val=String(v);
        }
        write(type,prefix+'.'+key,val);
      }
    };
    write('s','version','2.1.9');
    fields('frame','v',{origin:g.c0,seed_x:g.sx,seed_y:g.sy,q0:g.q0,u:g.u});
    fields('frame','d',{radius2:[4,16,64][s.radiusIndex??0]});
    g.axes.forEach((row,i)=>fields('camera.axis','v',{[i]:row}));
    fields('camera','v',{hidden:[s.z,s.w,...s.hidden]});
    fields('camera','d',{x:dot(g.axes[0],g.center),y:dot(g.axes[1],g.center),
      span:Math.min(48,Math.max(1e-7,g.span)),sigma:s.sigma,thickness:s.thickness});
    fields('camera','i',{bank:s.bank,depth_mode:s.depthMode,slab_mode:s.slabMode});
    fields('navigation','b',{ready:false,twist:s.twistMode});
    fields('navigation','d',{angle:Math.min(Math.PI/2,s.twist*Math.PI/180)});
    fields('navigation','v',{direction:dir});
    s.tangent.forEach((row,i)=>fields('navigation.tangent','v',{[i]:row}));
    g.axes.slice(2).forEach((row,i)=>{
      fields('navigation.core','v',{[i]:row});
      fields('navigation.singular','v',{[i]:row});
    });
    fields('grid','i',{width:900,height:900});
    fields('numerical','i',{kernel:g.square?0:1,dimension:16,precision:0,family:0});
    fields('numerical','u',{support:65535});
    fields('numerical','d',{lower_growth:0,full_lower_growth:0,tensor_scale:g.u[0]**2+g.u[1]**2});
    fields('numerical','v',{packed_u:g.u.map(Math.fround)});
    fields('parameters','i',{parameterPlane:s.plane,offsetDirection:s.offsetDirection<=8?s.offsetDirection:2,
      viewPlane:s.viewPlane<=8?s.viewPlane:0,slabMode:s.slabMode,radiusIndex:s.radiusIndex??0});
    fields('parameters','d',{offsetMagnitude:s.qImag,offsetReal:s.qReal,thickness:s.thickness,
      centerU:dot(g.c0,g.sx),centerV:dot(g.c0,g.sy)});
    fields('options','s',{seedImage:'',depthMap:'',depthModel:''});
    fields('options','b',{invertDepth:false,explicitDepthMix:false,useSobel:false,adaptive:true,noGenerate:false,noSIMD:false});
    fields('options','u',{seeds:100000,active:8192,cacheMB:128,diskCacheMB:0,blockSeeds:65536});
    fields('options','i',{entropyWindow:8,preset:s.scene||1,domain:s.domain??0,maxIter:g.steps,frames:100,
      render_order:s.renderOrder??0,image_level:s.imageLevel??6});
    fields('options','d',{splitThreshold:.02,responsiveness:s.responsiveness??.5,image_depth_mix:s.depthMix??.5});
    const pi=palettes.indexOf(s.palette);
    fields('display','i',{hue:s.hue??0,contrast:s.contrast??128,time:s.time??0,measure:s.measure??0,
      palette:pi>=4?pi-4:([1,5,2,0][pi]??1),axis:s.colourAxis??1,mode:s.mode??1});
    fields('display','b',{gate:s.gate,classicTone:s.classicTone,customMeasure:s.measureParams,
      customPalette:s.paletteParams,customAxis:s.axisWeights});
    fields('display','d',{exposure:s.exposure??1});
    fields('display','v',{measure_params:s.measureParams||[1,0,0,0],palette_params:s.paletteParams||[.6,.3,.85,.35,.32,.9,1,0],
      axis_weights:s.axisWeights||[1,0,0,0,0]});
    fields('session','b',{frozen:s.frozen,freeQ0:!!s.freeQ||s.offsetDirection>8,
      animate:s.animate,movieForward:s.movieForward??true,navVisible:s.navVisible,memVisible:s.memVisible,
      audioColor:s.audioColor,audioSpectrum:s.audioSpectrum,audioNotes:s.audioNotes});
    fields('session','i',{colorKnob:s.knob??0,unitPermutation:16*s.unitMap+s.unitSigns,page:0,audioMode:s.audioMode??0});
    fields('session','s',{audioProfile:profiles[s.audioProfile]||profiles[1]});
    fields('session','d',{speed:s.speed??.6,audioSlop:s.audioSlop??.8});
    return 'SEDONIBRUHT_SNAPSHOT 1 '+rows.length+'\n'+rows.join('')+'END_SNAPSHOT\n';
  }
  function exportDesktop(frames,replay){
    const chunks=[replay?'SEDONIBRUHT_REPLAY 2\n':'SEDONIBRUHT_NAVIGATION 1 BOOKMARKS\nLIMIT 0\nCOUNT 1\n'];
    let size=0,expanded=0,us=0,previous=[];
    for(let i=0;i<frames.length;i++){
      const [time,s]=frames[i],snapshot=nativeSnapshot(s),seq=i+1;
      expanded+=snapshot.length;
      requireValue(expanded<=64*1024*1024,'Expanded desktop replay exceeds 64 MiB. Use web JSON.');
      const event=i===0?'start':i===frames.length-1?'exit':'edit';
      us=Math.round(time*1e6);
      const hash=checksum(seq,us,encoder.encode(event),encoder.encode(snapshot));
      let body=snapshot,mode='F';
      if(replay){
        const lines=snapshot.match(/[^\n]*\n/g);
        if(i%64&&lines.length===previous.length){
          let delta='DELTA 1 '+lines.length+'\n';
          lines.forEach((line,k)=>{if(line!==previous[k])delta+=k+' '+line.length+'\n'+line});
          delta+='END_DELTA\n';
          if(delta.length<snapshot.length){body=delta;mode='D'}
        }
        previous=lines;
      }
      // Every emitted field above is ASCII. Lengths therefore equal byte counts.
      const header='RECORD '+seq+' '+us+' '+event.length+' '+snapshot.length+' '+hash;
      const text=header+(replay?' '+mode+' '+body.length:'')+'\n'+event+'\n'+body+'END_RECORD\n';
      size+=text.length;requireValue(size<fileLimit-256,'Desktop recording exceeds 32 MiB. Use web JSON.');
      chunks.push(text);
    }
    chunks.push(replay?'END_REPLAY '+frames.length+' '+us+'\n':'END_NAVIGATION\n');
    return new Blob(chunks,{type:'application/octet-stream'});
  }

  function readWeb(bytes,model){
    const file=JSON.parse(decoder.decode(bytes));
    requireValue(file?.format===format&&file.version===version,'Unsupported web view file');
    if(file.kind==='view')return [[0,sanitize(file.state,model)]];
    const rows=file.frames;
    requireValue(file.kind==='replay'&&Array.isArray(rows)&&rows.length&&rows.length<=frameLimit,'Invalid replay');
    let last=0;
    return rows.map((r,i)=>{
      requireValue(Array.isArray(r)&&r.length===2&&Number.isFinite(r[0])&&
        (i?r[0]>=last:r[0]===0)&&r[0]<=1e10,'Invalid replay time');
      last=r[0];
      return [last,sanitize(r[1],model)];
    });
  }
  function read(bytes,model){
    requireValue(bytes.length&&bytes.length<=fileLimit,'Select a view or replay file under 32 MiB');
    return bytes[0]===83?desktop(bytes,model):readWeb(bytes,model);
  }
  function download(blob,name){
    const a=document.createElement('a');
    a.download=name;a.href=URL.createObjectURL(blob);
    try{a.click()}finally{setTimeout(()=>URL.revokeObjectURL(a.href),30000)}
  }
  function localBookmarks(model){
    let stored;
    try{stored=JSON.parse(localStorage.getItem(markKey))}catch{}
    const marks=[];
    if(Array.isArray(stored))for(const item of stored.slice(0,100)){
      if(typeof item?.name!=='string')continue;
      try{marks.push({name:item.name.slice(0,64),state:sanitize(item.state,model)})}catch{}
    }
    return marks;
  }
  function smallName(s){
    return String(s||'').trim().replace(/[\u0000-\u001f\u007f<>]/g,'').slice(0,64);
  }
  function packHash(value){
    const bytes=encoder.encode(JSON.stringify(value));let text='';
    for(const byte of bytes)text+=String.fromCharCode(byte);
    return '#s2='+btoa(text).replace(/\+/g,'-').replace(/\//g,'_').replace(/=+$/,'');
  }
  function fromHash(hash){
    requireValue(typeof hash==='string'&&hash.length<45000&&/^#s2=[A-Za-z0-9_-]+$/.test(hash),'Invalid view link');
    const raw=atob(hash.slice(4).replace(/-/g,'+').replace(/_/g,'/'));
    return JSON.parse(decoder.decode(Uint8Array.from(raw,c=>c.charCodeAt(0))));
  }

  return class OrbitJourney{
    constructor({getState,applyState,status=()=>{},onChange=()=>{}}){
      this.getState=getState;this.applyState=applyState;
      this.status=status;this.onChange=onChange;
      this.recording=this.playing=this.paused=false;
      this.time=0;this.rate=1;this.frames=[];this._next=0;
      this._raf=0;this._epoch=0;this._report=0;
      this._queue=0;this._index=0;this._applying=false;
      this._model=this._capture();this._history=[this._model];
      this.bookmarks=localBookmarks(this._model);this._film=null;this._request=0;
      this._visibility=()=>{if(this.playing)this._epoch=now()};
      if(typeof document!=='undefined')document.addEventListener('visibilitychange',this._visibility);
    }
    _capture(){
      const s={...this.getState()};
      // Audio envelopes are transient. Recorder and file settings stay local.
      for(const k of ['mod','file','audioFile','imageFile','pixels','backend','device','hz','quality'])delete s[k];
      return clone(s);
    }
    _apply(s){
      this._applying=true;
      try{this.applyState(clone(s))}finally{this._applying=false}
    }
    _store(s){
      if(equal(this._history[this._index],s))return;
      this._history.splice(this._index+1);
      this._history.push(s);
      if(this._history.length>128)this._history.shift();
      this._index=this._history.length-1;
    }
    _flush(){
      if(!this._queue)return;
      clearTimeout(this._queue);this._queue=0;
      this._store(this._capture());
    }
    get canBack(){return !!this._queue||this._index>0}
    get canForward(){return !this._queue&&this._index+1<this._history.length}
    get hasReplay(){return this.frames.length>1&&!this.recording}
    get duration(){return this.recording?Math.max(0,now()-this._started):this.frames.at(-1)?.[0]||0}
    get filming(){return !!this._film&&!this._film.stopping}
    changed(){
      if(this._applying)return;
      if(this.playing)this.takeover(false);
      // One undo step per burst of pointer or keyboard edits.
      const first=!this._queue;
      clearTimeout(this._queue);
      this._queue=setTimeout(()=>{this._flush();this.onChange()},240);
      if(this.recording)this._captureStep(false);
      if(first)this.onChange();
    }
    _move(n){
      if(this.playing)this.takeover();
      this._flush();
      if(this._index+n>=0&&this._index+n<this._history.length){
        this._index+=n;this._apply(this._history[this._index]);
        if(this.recording)this._captureStep(true);
      }
      this.onChange();
    }
    back(){this._move(-1)}
    forward(){this._move(1)}
    _saveMarks(){
      try{localStorage.setItem(markKey,JSON.stringify(this.bookmarks));return true}
      catch{this.status('Browser storage is unavailable. Export this view to keep it.');return false}
    }
    bookmark(name=''){
      if(this.bookmarks.length>=100){this.status('Remove an older bookmark to save a new one.');return false}
      const label=smallName(name)||'View '+(this.bookmarks.length+1);
      this.bookmarks.push({name:label,state:this._capture()});
      if(this._saveMarks())this.status('Bookmark saved');
      this.onChange();return true;
    }
    remove(index){
      if(!Number.isInteger(index)||index<0||index>=this.bookmarks.length)return;
      this.bookmarks.splice(index,1);this._saveMarks();this.onChange();
    }
    _visit(s){
      if(this.playing)this.takeover();
      this._flush();this._apply(s);this._store(this._capture());
      if(this.recording)this._captureStep(true);
      this.onChange();
    }
    restore(index){
      if(Number.isInteger(index)&&this.bookmarks[index])this._visit(this.bookmarks[index].state);
    }
    hash(){return packHash(this._capture())}
    loadHash(hash){
      if(!hash?.startsWith('#s2='))return false;
      try{this._visit(sanitize(fromHash(hash),this._model));return true}
      catch{this.status('Could not open this view link.');return false}
    }
    // 20 Hz recording with a final sample for trailing edits. No recordings
    // start on load. Browser replay files do not include camera or mic handles.
    start(){
      if(this.recording)return;
      if(this.playing)this.takeover();
      this._flush();this._started=now();this._report=0;this._dirty=false;
      this.frames=[[0,this._capture()]];this._bytes=JSON.stringify(this.frames).length;
      this.recording=true;this.time=0;this._next=0;
      this._schedule();this.onChange();this.status('Recording navigation');
    }
    _captureStep(force){
      const t=now()-this._started;
      if(!force&&t-this.frames.at(-1)[0]<.05){this._dirty=true;return}
      this._dirty=false;
      const frame=[t,this._capture()];
      if(!force&&equal(frame[1],this.frames.at(-1)[1]))return;
      this._bytes+=encoder.encode(JSON.stringify(frame)).length+1;
      if(this.frames.length>=frameLimit||this._bytes>=fileLimit-1024){
        this.recording=false;this._cancel();this.time=0;
        this.status('Recording limit reached. The recorded portion is ready to export.');
        this.onChange();return;
      }
      this.frames.push(frame);
    }
    stop(){
      if(this.recording){
        this._captureStep(true);
        if(!this.recording)return;
        this.recording=false;this._cancel();this.time=0;this._next=0;
        this.status('Navigation recorded');this.onChange();
      }else if(this.playing)this.takeover();
    }
    play(){
      if(!this.hasReplay)return;
      if(this.playing){if(this.paused)this.pause();return}
      this._flush();this.playing=true;this.paused=false;
      this.time=0;this._epoch=now();this._report=0;this._next=0;
      this._advance();this._schedule();this.onChange();
    }
    pause(){
      if(!this.playing)return;
      if(!this.paused)this._clock();
      this.paused=!this.paused;this._epoch=now();
      if(this.paused)this._cancel();else this._schedule();
      this.onChange();
    }
    takeover(store=true){
      if(!this.playing)return;
      this.playing=this.paused=false;this._cancel();
      if(store)this._store(this._capture());
      this.onChange();
    }
    _clock(){
      const t=now();
      if(this.playing&&!this.paused)this.time=Math.min(this.duration,this.time+Math.max(0,t-this._epoch)*this.rate);
      this._epoch=t;
    }
    setRate(value){
      const x=Number(value);
      if(!Number.isFinite(x)||x<=0)return;
      this._clock();this.rate=Math.max(1/64,Math.min(64,x));this.onChange();
    }
    _advance(){
      // Preserve exact parameter snapshots instead of interpolating frames
      // through invalid bases. The last due state owns a given display frame.
      const start=this._next;
      while(this._next<this.frames.length&&this.frames[this._next][0]<=this.time)this._next++;
      if(this._next>start)this._apply(this.frames[this._next-1][1]);
    }
    seek(seconds){
      if(!this.hasReplay||!Number.isFinite(Number(seconds)))return;
      if(!this.playing){this._flush();this.playing=true;this.paused=true}
      this.time=Math.max(0,Math.min(this.duration,Number(seconds)));this._epoch=now();
      let low=0,high=this.frames.length;
      while(high-low>1){
        const i=(low+high)>>1;
        if(this.frames[i][0]<=this.time)low=i;else high=i;
      }
      this._next=low;this._advance();this.onChange();
    }
    _schedule(){
      if(!this._raf)this._raf=requestAnimationFrame(()=>{this._raf=0;this._tick()});
    }
    _cancel(){if(this._raf)cancelAnimationFrame(this._raf);this._raf=0}
    _tick(){
      if(this.recording){
        this.time=this.duration;
        if(this._dirty)this._captureStep(false);
      }else if(this.playing&&!this.paused){
        this._clock();this._advance();
        if(this._next>=this.frames.length){this.takeover();this.status('Replay complete');return}
      }else return;
      if(now()-this._report>=.2){this._report=now();this.onChange()}
      if(this.recording||(this.playing&&!this.paused))this._schedule();
    }
    _save(kind,body){
      const text=JSON.stringify({format,version,kind,...body});
      download(new Blob([text],{type:'application/json'}),'sedonibruht-'+kind+'-'+stamp()+'.json');
    }
    _desktop(replay){
      try{
        if(replay&&this.recording)this.stop();
        requireValue(!replay||this.hasReplay,'Record or import a replay first.');
        const frames=replay?this.frames:[[0,this._capture()]];
        const blob=exportDesktop(frames,replay);
        download(blob,'sedonibruht-'+stamp()+(replay?'.replay':'.params'));
        this.status(frames.some(([,s])=>palettes.indexOf(s.palette)<4&&!s.paletteParams)
          ?'Desktop file saved with the nearest native palette.':'Desktop file saved');
        return true;
      }catch(e){this.status(e.message);return false}
    }
    saveDesktopView(){return this._desktop(false)}
    saveDesktopReplay(){return this._desktop(true)}
    saveView(){this._save('view',{state:this._capture()})}
    saveReplay(){
      if(this.recording)this.stop();
      if(this.hasReplay)this._save('replay',{frames:this.frames});
      else this.status('Record or import a replay first.');
    }
    async load(file){
      if(!file)return false;
      const ticket=++this._request;
      try{
        requireValue(!this.recording,'Stop recording before opening another file.');
        requireValue(file.size>0&&file.size<=fileLimit,'Select a view or replay file under 32 MiB');
        const bytes=new Uint8Array(await file.arrayBuffer());
        if(ticket!==this._request)return false;
        requireValue(!this.recording,'Stop recording before opening another file.');
        const rows=read(bytes,this._model);
        this._visit(rows[0][1]);
        if(rows.length>1){this.frames=rows;this.time=0;this._next=0}
        const native=bytes[0]===83;
        const note=rows.some(r=>r[1].domain===4)?' Reopen the seed image locally.':'';
        this.status((rows.length===1?'View loaded':'Replay ready · '+rows.length+' states')+
          (native?' · mapped from desktop':'')+note);
        this.onChange();return true;
      }catch(e){this.status('Cannot load view. '+(e instanceof SyntaxError?'Invalid JSON.':e.message));return false}
    }
    // Capture only the rendering canvas. The track carries no microphone
    // audio and the browser never asks for permission to record the screen.
    video(canvasOrGetter,hz=20){
      if(this._film){this._finishVideo();return}
      let stream;
      try{
        const get=typeof canvasOrGetter==='function'?canvasOrGetter:()=>canvasOrGetter;
        const source=get();
        requireValue(source?.width&&source.height&&source.captureStream&&typeof MediaRecorder!=='undefined',
          'Canvas video recording is unavailable in this browser.');
        stream=source.captureStream(Math.min(60,Math.max(1,Number(hz)||20)));
        const mimeType=['video/webm;codecs=vp9','video/webm;codecs=vp8','video/webm','video/mp4']
          .find(type=>MediaRecorder.isTypeSupported?.(type));
        const recorder=new MediaRecorder(stream,mimeType?{mimeType}:{});
        const film={stream,recorder,chunks:[],stopping:false,bytes:0,width:source.width,height:source.height,timer:0};
        const cleanup=()=>{
          clearInterval(film.timer);
          stream.getTracks().forEach(track=>track.stop());
          if(this._film===film)this._film=null;
        };
        recorder.ondataavailable=e=>{
          if(!e.data.size)return;
          film.chunks.push(e.data);film.bytes+=e.data.size;
          if(film.bytes>=192*1024*1024&&this._film===film)this._finishVideo('Video size limit reached');
        };
        recorder.onerror=()=>{film.reason='Video recorder interrupted';this._finishVideo(film.reason)};
        recorder.onstop=()=>{
          cleanup();
          if(film.chunks.length){
            const type=recorder.mimeType||film.chunks[0].type||mimeType||'video/webm';
            const ext=type.includes('mp4')?'mp4':'webm';
            download(new Blob(film.chunks,{type}),'sedonibruht-'+stamp()+'.'+ext);
            this.status((film.reason?film.reason+'. ':'')+'Video exported');
          }else this.status('No frames recorded. Resume rendering and try again.');
          this.onChange();
        };
        recorder.start(1000);this._film=film;
        film.timer=setInterval(()=>{
          if(source!==get()||source.width!==film.width||source.height!==film.height)this._finishVideo('Canvas changed');
        },200);
        this.status('Recording video');this.onChange();
      }catch(e){
        stream?.getTracks().forEach(track=>track.stop());this._film=null;
        this.status('Cannot record. '+e.message);this.onChange();
      }
    }
    _finishVideo(reason=''){
      const f=this._film;
      if(!f||f.stopping)return;
      clearInterval(f.timer);f.stopping=true;f.reason=reason;
      if(f.recorder.state!=='inactive')f.recorder.stop();
      this.onChange();
    }
    dispose(){
      this._request++;this._cancel();this._finishVideo();clearTimeout(this._queue);
      if(typeof document!=='undefined')document.removeEventListener('visibilitychange',this._visibility);
    }
  };
})();
if(typeof module!=='undefined')module.exports=OrbitJourney;

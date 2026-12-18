// Browser adaptation of the 2.1.9 chirped, octave-scheduled audio analysis.
// The bank has no DOM dependencies. Its complete source also runs in a worker.
class OrbitNoteBank {
  static get profileData(){
    // cycles, window bounds (s), sweep bounds, attack/release pairs, softness
    return [
      [3,.052,.130,.004,.040,.75,.35,.72,.32,1.4],
      [6,.070,.460,.001,.025,.48,.22,.48,.22,.8],
      [2.1,.055,.105,.015,.160,.95,.33,.94,.42,1.8],
      [5,.065,.800,.008,.190,.55,.16,.53,.18,2.1]
    ];
  }
  constructor(rate,profile=1,slop){
    this.rate=rate;
    this.hop=Math.round(rate/20);
    this.samples=new Float32Array(65536+this.hop);
    this.updates=[1,1,1,2,2,3,4,6,8];
    this.set(profile,slop);
  }
  set(profile,slop=OrbitNoteBank.profileData[profile][9]){
    const rebuild=this.profile!==profile;
    if(!rebuild&&slop===this.slop)return;
    this.profile=profile;
    this.slop=slop;
    if(rebuild){
      this.p=OrbitNoteBank.profileData[profile];
      this.kernels=Array.from({length:108},(_,n)=>this.kernel(440*2**((16+n-69)/12)));
      this.low=profile===3?[6,8.5,12,17].map(f=>this.kernel(f,true)):[];
      this.reset(false);
    }
    this.weights=this.kernels.map(({f},n)=>{
      const bass=Math.max(0,Math.min(1,Math.log2(500/f)/4.7));
      const sigma=Math.max(profile===0?2.3:profile===2?2.8:0,.30+slop*2.15*bass*bass);
      const radius=Math.min(20,Math.ceil(3*sigma)),start=Math.max(0,n-radius),end=Math.min(108,n+radius+1);
      const weights=Float64Array.from({length:end-start},(_,k)=>Math.exp(-.5*((start+k-n)/sigma)**2));
      const sum=weights.reduce((s,v)=>s+v);
      return {start,weights:weights.map(w=>w/sum)};
    });
  }
  reset(clear=true){
    if(clear)this.samples.fill(0);
    this.notes=new Float64Array(108);
    this.previous=new Float64Array(108);
    this.raw=new Float64Array(108);
    this.bands=new Float64Array(9);
    this.sub=0;
  }
  kernel(f,low=false){
    const [cycles,short,long,lo,hi]=this.p;
    const bass=Math.max(0,Math.min(1,Math.log2(640/f)/5));
    const sec=low?Math.min(.95,Math.max(.30,5/f)):Math.max(short,Math.min(long,cycles/f));
    const len=Math.min(65536,Math.max(256,Math.ceil(sec*this.rate)));
    const sweep=low ? .08 : lo+(hi-lo)*bass*bass;
    const slope=sweep*f*this.rate/len;
    const re=new Float32Array(len),im=new Float32Array(len);
    let dr=0,di=0;
    for(let j=0;j<len;j++){
      const t=(j-.5*(len-1))/this.rate;
      const angle=2*Math.PI*(f*t+.5*slope*t*t);
      const w=2*(1-Math.cos(2*Math.PI*j/(len-1)))/(len-1);
      re[j]=w*Math.cos(angle);im[j]=-w*Math.sin(angle);dr+=re[j];di+=im[j];
    }
    const bell=(center,width)=>Math.exp(-.5*(Math.log2(f/center)/width)**2);
    const gain=[.22+.9*bell(950,2.1),1,.53+.48*bell(95,1.25)+.60*bell(4300,1.65),.07+1.50/(1+(f/120)**2)][this.profile];
    return {f,re,im,dr,di,gain};
  }
  amplitude({f,re,im,dr,di},end,low=false){
    if(f>=this.rate/2)return 0;
    const x=this.samples,start=end-re.length;
    let r=0,i=0,mean=0;
    for(let j=0;j<re.length;j++){
      const v=x[start+j];r+=v*re[j];i+=v*im[j];
      if(low)mean+=v;
    }
    if(low){mean/=re.length;r-=mean*dr;i-=mean*di}
    const signal=Math.max(0,Math.hypot(r,i)-(low ? .0001 : .00008));
    return Math.sqrt(signal/(.02+signal));
  }
  process(chunk){
    if(chunk.length!==this.hop)throw RangeError('Unexpected audio hop');
    this.samples.copyWithin(0,this.hop);
    this.samples.set(chunk,65536);
    // Split a 50 ms packet at the native octave hop boundaries. The last
    // slot updates every octave before any cross-octave smoothing.
    for(let slot=1;slot<=24;slot++){
      const end=65536+Math.round(this.hop*slot/24);
      for(let b=0;b<9;b++)if(slot*this.updates[b]%24===0){
        for(let n=b*12;n<(b+1)*12;n++){
          const k=this.kernels[n],v=this.amplitude(k,end)*k.gain;
          this.raw[n]=Math.min(1,this.profile===2 ? .22*v+2.6*Math.max(0,v-this.previous[n]):v);
          this.previous[n]=v;
        }
      }
      for(let b=0;b<9;b++)if(slot*this.updates[b]%24===0){
        const dt=this.hop*20/this.rate/this.updates[b];
        let power=0;
        for(let n=b*12;n<(b+1)*12;n++){
          const {start,weights}=this.weights[n];
          let target=0;
          for(let j=0;j<weights.length;j++)target+=weights[j]*this.raw[start+j];
          const a=1-(1-this.p[target>this.notes[n]?5:6])**dt;
          this.notes[n]+=a*(target-this.notes[n]);power+=this.notes[n]**2;
        }
        const level=Math.sqrt(power/12);
        this.bands[b]+=(1-(1-this.p[level>this.bands[b]?7:8])**dt)*(level-this.bands[b]);
      }
    }
    const bands=Float32Array.from(this.bands);
    if(this.low.length){
      let power=0;
      for(const k of this.low)power+=this.amplitude(k,this.samples.length,true)**2;
      const target=Math.sqrt(power/this.low.length);
      this.sub+=(target>this.sub ? .5 : .16)*(target-this.sub);
      bands[0]=Math.min(1,.67*bands[0]+.58*this.sub);
    }
    return {bands,notes:Float32Array.from(this.notes),sub:this.sub};
  }
}

function orbitAudioWorker(){
  let bank;
  self.onmessage=({data:m})=>{
    if(m.rate)bank=new OrbitNoteBank(m.rate,m.profile,m.slop);
    else if(m.chunk){
      if(m.skip)bank.reset();
      self.postMessage({version:m.version,data:bank.process(m.chunk)});
    }else bank.set(m.profile,m.slop);
  };
}

// No output bus. The microphone graph terminates at the analysis tap.
function orbitCaptureModule(){
  class OrbitCapture extends AudioWorkletProcessor {
    constructor(){
      super();this.hop=Math.round(sampleRate/20);this.block=new Float32Array(this.hop);this.n=0;
    }
    process(inputs){
      const input=inputs[0];
      if(!input.length)return true;
      for(let j=0;j<input[0].length;j++){
        let v=0;
        for(let c=0;c<input.length;c++)v+=input[c][j];
        this.block[this.n++]=v/input.length;
        if(this.n===this.hop){
          this.port.postMessage(this.block,[this.block.buffer]);
          this.block=new Float32Array(this.hop);this.n=0;
        }
      }
      return true;
    }
  }
  registerProcessor('orbit-capture',OrbitCapture);
}

class OrbitAudio {
  static get profiles(){return ['Speech','Tonal music','Percussive music','Bass / subsonic']}
  static get modes(){return ['Octave RGB','Pitch hue','Pitch saturation','Octave hue','Note brightness','Chroma tint','Note hue / octave sat','Octave hue / note sat']}
  static get slops(){return OrbitNoteBank.profileData.map(row=>row[9])}
  static get colors(){return [[1,.15,.15],[1,.48,.08],[.95,.90,.10],[.20,1,.22],[.08,.92,.68],[.12,.75,1],[.20,.35,1],[.67,.25,1],[1,.24,.76]]}
  static hue(h,s=1){
    return [0,4,2].map(i=>1-s*Math.max(0,Math.min(1,5-(6*h+i)%6,(6*h+i)%6-1)));
  }
  static mix(data,mode,enabled){
    const idle={level:0,note:'—',mod:[1,0,0,0,0]};
    if(!data)return idle;
    const {notes,bands}=data;
    let total=0,x=0,y=0,octaveSum=0,best=0,strongest=0;
    const bins=new Float64Array(12);
    for(let n=0;n<108;n++){
      const v=notes[n]**2;
      bins[(n+16)%12]+=v;total+=v;octaveSum+=Math.floor(n/12)*v;
      if(v>best){best=v;strongest=n+16}
    }
    if(total<1e-10)return idle;
    const chroma=[0,0,0],mix=[0,0,0],colors=OrbitAudio.colors;
    for(let i=0;i<12;i++){
      const a=i*Math.PI/6;
      x+=bins[i]*Math.cos(a);y+=bins[i]*Math.sin(a);
      const rgb=OrbitAudio.hue(i/12);
      for(let k=0;k<3;k++)chroma[k]+=bins[i]*rgb[k];
    }
    for(let i=0;i<9;i++)for(let k=0;k<3;k++)mix[k]+=colors[i][k]*bands[i];
    const normalize=rgb=>{const peak=Math.max(...rgb);return rgb.map(v=>peak>1e-9?v/peak:1)};
    const a=Math.min(1,3*Math.sqrt(total/108)),sat=Math.min(1,Math.hypot(x,y)/total);
    const octave=octaveSum/total/9;
    const pitchRGB=OrbitAudio.hue((Math.atan2(y,x)/(2*Math.PI)+1)%1,.94);
    const octaveRGB=OrbitAudio.hue(octave,.94);
    const tint=(rgb,w)=>[1-w,0,w*rgb[0],w*rgb[1],w*rgb[2]];
    const note=['C','C♯','D','D♯','E','F','F♯','G','G♯','A','A♯','B'][strongest%12]+(Math.floor(strongest/12)-1);
    // The original eight RGB transforms all reduce to two scalar gains
    // and one tint vector. The receiving renderer applies them after tone mapping.
    let mod=idle.mod;
    if(enabled)switch(mode){
      case 0:mod=tint(normalize(mix),a*.5);break;
      case 1:mod=tint(pitchRGB,a*(.35+.55*sat));break;
      case 2:mod=[a*sat,1-a*sat,0,0,0];break;
      case 3:mod=tint(octaveRGB,.8*a);break;
      case 4:mod=[.5+.5*a,0,0,0,0];break;
      case 5:mod=tint(normalize(chroma),.8*a);break;
      case 6:mod=tint(pitchRGB,a*(.35+.45*octave));break;
      case 7:mod=tint(octaveRGB,a*(.2+.7*sat));break;
    }
    return {level:a,note,mod};
  }

  constructor(canvas,onUpdate=()=>{}){
    this.canvas=canvas;this.onUpdate=onUpdate;
    if(canvas){canvas.width=900;canvas.height=144;canvas.hidden=true}
    this.source='off';this.name='';this.version=0;this.epoch=0;
    this.cfg={profile:1,mode:0,slop:.8,color:false,spectrum:false,notes:true};
    this.noteColors=Array.from({length:108},(_,i)=>OrbitAudio.hue((i+16)%12/12,.9));
    this.bandColors=OrbitAudio.colors;
  }
  get playing(){return this.source==='mic'||(this.source==='file'&&!this.element.paused&&!this.element.ended)}
  configure(state={}){
    const was=this.cfg;
    const profile=Math.max(0,Math.min(3,Number(state.audioProfile??was.profile)|0));
    const pref=profile!==was.profile?OrbitAudio.slops[profile]:was.slop;
    const next={
      profile,mode:Math.max(0,Math.min(7,Number(state.audioMode??was.mode)|0)),
      slop:Number.isFinite(state.audioSlop)?Math.max(0,Math.min(3.5,state.audioSlop)):pref,
      color:!!(state.audioColor??was.color),spectrum:!!(state.audioSpectrum??was.spectrum),
      notes:!!(state.audioNotes??was.notes)
    };
    if(Object.keys(was).every(k=>was[k]===next[k]))return;
    this.cfg=next;
    if(next.profile!==was.profile||next.slop!==was.slop){
      this.version++;
      this.worker?.postMessage(next);
      this.local?.set(profile,next.slop);
      if(next.profile!==was.profile)this.last=null;
    }
    this.publish();
  }
  publish(error=''){
    if(this.canvas){
      this.canvas.hidden=!(this.cfg.spectrum&&this.source!=='off');
      if(!this.canvas.hidden)this.draw();
      else this.canvas.getContext('2d')?.clearRect(0,0,900,144);
    }
    this.onUpdate({
      source:this.source,name:this.name,playing:this.playing,error,
      ...OrbitAudio.mix(this.playing?this.last:null,this.cfg.mode,this.cfg.color)
    });
  }
  append(data){
    this.last=data;
    if(this.canvas){
      const ctx=this.sheet.getContext('2d');
      const col=this.column.data;
      for(let n=0;n<117;n++){
        const color=n<108?this.noteColors[n]:this.bandColors[n-108];
        const v=255*(n<108?data.notes[n]:data.bands[n-108])**.8;
        const i=4*(116-n);
        for(let k=0;k<3;k++)col[i+k]=Math.round(color[k]*v);
        col[i+3]=255;
      }
      ctx.putImageData(this.column,this.x,0);this.x=(this.x+1)%900;
    }
    this.publish();
  }
  draw(){
    if(!this.sheet)return;
    const ctx=this.canvas.getContext('2d'),x=this.x;
    const top=this.cfg.notes?9:0,count=this.cfg.notes?108:9;
    ctx.save();
    ctx.clearRect(0,0,900,144);
    ctx.fillStyle='rgba(3,10,19,.82)';ctx.fillRect(0,0,900,144);
    ctx.globalCompositeOperation='screen';
    ctx.imageSmoothingEnabled=false;
    ctx.drawImage(this.sheet,x,top,900-x,count,0,0,900-x,144);
    if(x)ctx.drawImage(this.sheet,0,top,x,count,900-x,0,x,144);
    ctx.globalCompositeOperation='source-over';
    ctx.font='11px ui-monospace,monospace';
    ctx.textBaseline='middle';
    for(let i=0;i<9;i++){
      const y=128-i*16;
      ctx.fillStyle='rgba(176,218,235,.14)';ctx.fillRect(0,y,900,1);
      if(i%2===0){
        ctx.fillStyle='rgba(3,10,19,.78)';ctx.fillRect(0,y+1,44,15);
        ctx.fillStyle='#bed5df';
        ctx.fillText(this.cfg.notes?'E'+i:Math.round(440*2**((16+i*12-69)/12))+' Hz',4,y+8);
      }
    }
    ctx.restore();
  }
  receive(chunk){
    if(!this.playing||this.source==='off')return;
    if(this.worker){
      if(this.inflight>=3){this.skip=true;return}
      this.inflight++;
      this.worker.postMessage({chunk,version:this.version,skip:this.skip},[chunk.buffer]);
    }else{
      if(this.skip)this.local.reset();
      this.append(this.local.process(chunk));
    }
    this.skip=false;
  }
  setupBank(rate){
    const local=()=>{
      this.worker?.terminate();this.worker=null;
      this.local=new OrbitNoteBank(rate,this.cfg.profile,this.cfg.slop);
    };
    const script="'use strict';\n"+OrbitNoteBank.toString()+'\n('+orbitAudioWorker.toString()+')();';
    let uri;
    try{
      uri=URL.createObjectURL(new Blob([script],{type:'text/javascript'}));
      const worker=new Worker(uri);
      this.worker=worker;
      worker.onmessage=({data:m})=>{
        if(worker!==this.worker)return;
        this.inflight--;
        if(m.version===this.version&&this.playing)this.append(m.data);
      };
      worker.onerror=e=>{e.preventDefault();if(worker===this.worker)local()};
      worker.postMessage({...this.cfg,rate});
    }catch{local()}
    finally{if(uri)URL.revokeObjectURL(uri)}
  }
  async setupTap(id){
    const ctx=this.context;
    if(ctx.audioWorklet&&typeof AudioWorkletNode!=='undefined'){
      let uri;
      try{
        const script='('+orbitCaptureModule.toString()+')();';
        uri=URL.createObjectURL(new Blob([script],{type:'text/javascript'}));
        await ctx.audioWorklet.addModule(uri);
        if(this.epoch!==id)return;
        const node=new AudioWorkletNode(ctx,'orbit-capture',{numberOfInputs:1,numberOfOutputs:0});
        node.port.onmessage=({data:block})=>{if(this.tap===node)this.receive(block)};
        node.onprocessorerror=()=>{if(this.tap===node)this.stop('Audio analysis stopped. Reopen the source to try again.')};
        this.tap=node;return;
      }catch{/* Inline audio worklets may be disabled in local pages. */}
      finally{if(uri)URL.revokeObjectURL(uri)}
    }
    if(this.epoch!==id)return;
    // Analysis-only fallback. Use the most recent 50 ms, never connect
    // this tap or microphone input to the playback destination.
    const hop=Math.round(ctx.sampleRate/20);
    const analyser=ctx.createAnalyser();
    analyser.fftSize=2**Math.ceil(Math.log2(hop));
    const samples=new Float32Array(analyser.fftSize);
    this.tap=analyser;
    this.timer=setInterval(()=>{
      if(id!==this.epoch||!this.playing)return;
      analyser.getFloatTimeDomainData(samples);
      this.receive(samples.slice(-hop));
    },50);
  }
  async mic(){return this.start('mic')}
  async file(file){
    if(!file)throw Error('Choose a local audio file.');
    return this.start('file',file);
  }
  async start(kind,file){
    if(this.closed)throw Error('Audio has been shut down.');
    if(kind!=='mic'&&kind!=='file')throw Error('Unknown audio source.');
    const Context=globalThis.AudioContext||globalThis.webkitAudioContext;
    if(!Context)throw Error('Web Audio is unavailable in this browser.');
    if(kind==='mic'&&!globalThis.navigator?.mediaDevices?.getUserMedia)
      throw Error('Microphone access requires a browser with recording permission on HTTPS or localhost.');
    this.stop();
    const id=this.epoch;
    try{
      const ctx=this.context=new Context();
      const ready=ctx.resume();
      this.inflight=0;this.skip=false;
      if(this.canvas){
        this.sheet=document.createElement('canvas');
        this.sheet.width=900;this.sheet.height=117;
        this.column=this.sheet.getContext('2d').createImageData(1,117);this.x=0;
      }
      let open;
      if(kind==='mic'){
        open=navigator.mediaDevices.getUserMedia({audio:{channelCount:1,autoGainControl:false,echoCancellation:false,noiseSuppression:false}}).then(stream=>{
          if(this.epoch!==id){for(const t of stream.getTracks())t.stop();return}
          this.stream=stream;
          for(const track of stream.getTracks())track.onended=()=>{if(id===this.epoch)this.stop('Microphone disconnected.')};
          this.sourceNode=ctx.createMediaStreamSource(stream);
        });
      }else{
        const el=this.element=new Audio();
        el.src=this.url=URL.createObjectURL(file);
        this.sourceNode=ctx.createMediaElementSource(el);
        // Only locally selected files are played through the speakers.
        this.sourceNode.connect(ctx.destination);
        open=el.play();
      }
      await Promise.all([ready,open,this.setupTap(id)]);
      if(id!==this.epoch)return;
      this.name=kind==='mic'?'Microphone':file.name;
      this.source=kind;
      this.setupBank(ctx.sampleRate);
      this.sourceNode.connect(this.tap);
      if(this.element){
        const el=this.element;
        el.onplay=el.onpause=el.onended=()=>{
          if(id!==this.epoch)return;
          if(!this.playing){this.skip=true;this.version++;this.last=null}
          this.publish();
        };
        el.onerror=()=>{if(id===this.epoch)this.stop('Cannot read this audio file. Try a local WAV or MP3.')};
      }
      this.publish();
    }catch(error){
      if(this.epoch!==id)return;
      this.stop();
      if(error.name==='NotAllowedError')throw Error(kind==='mic'?'Microphone permission was denied.':'The browser blocked audio playback.');
      if(kind==='file'&&error.name==='NotSupportedError')throw Error('Unsupported audio format. Try a local WAV or MP3.');
      throw error;
    }
  }
  async toggle(){
    const el=this.element;
    if(this.source!=='file'||!el)return;
    if(!el.paused&&!el.ended){el.pause();return}
    if(el.ended)el.currentTime=0;
    await Promise.all([this.context.resume(),el.play()]);
  }
  stop(error=''){
    this.epoch++;this.version++;
    if(this.timer)clearInterval(this.timer);
    this.timer=null;
    if(this.stream)for(const track of this.stream.getTracks()){track.onended=null;track.stop()}
    if(this.element){
      const el=this.element;
      el.onplay=el.onpause=el.onended=el.onerror=null;
      el.pause();el.removeAttribute('src');el.load();
    }
    this.sourceNode?.disconnect();
    this.tap?.port?.close();
    this.worker?.terminate();
    if(this.url)URL.revokeObjectURL(this.url);
    if(this.context&&this.context.state!=='closed')this.context.close().catch(()=>{});
    this.sheet=this.column=this.url=this.stream=this.element=this.sourceNode=this.tap=this.context=this.worker=this.local=this.last=null;
    this.source='off';this.name='';
    this.publish(typeof error==='string'?error:'');
  }
  destroy(){this.closed=true;this.stop();this.onUpdate=()=>{}}
}
if(typeof module!=='undefined')module.exports={OrbitAudio,OrbitNoteBank,orbitAudioWorker,orbitCaptureModule};

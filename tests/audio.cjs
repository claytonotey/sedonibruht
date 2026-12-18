'use strict';
// Run node tests/audio.cjs from the source root. No device, permission or network required.
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),os=require('node:os'),vm=require('node:vm');
const {execFileSync}=require('node:child_process');
const {OrbitNoteBank,OrbitAudio,orbitAudioWorker,orbitCaptureModule}=require('../web/audio.js');
const tone=(f,h=0,amp=.08)=>Float32Array.from({length:2400},(_,i)=>amp*Math.sin(2*Math.PI*f*(h*2400+i)/48000));
const bank=new OrbitNoteBank(48000);
const zero=bank.process(tone(0));
assert.deepEqual(OrbitAudio.mix(zero,2,true),{level:0,note:'—',mod:[1,0,0,0,0]});
assert.throws(()=>bank.process(tone(0).slice(0,2399)));
for(const [f,name] of [[440,'A4'],[261.6256,'C4'],[880,'A5']]){
  let data;
  for(let t=0;t<20;t++)data=bank.process(tone(f,t));
  assert.equal(OrbitAudio.mix(data,0,true).note,name);
  assert.deepEqual(OrbitAudio.mix(data,1,false).mod,[1,0,0,0,0]);
  for(let i=0;i<8;i++)assert(OrbitAudio.mix(data,i,true).mod.every(v=>v>=0&&v<=1));
}
bank.set(3);
for(let t=0;t<24;t++)bank.process(tone(12,t));
assert(bank.sub>.3);
bank.reset();bank.samples.fill(.2);
for(let t=0;t<24;t++)bank.process(new Float32Array(2400).fill(.2));
assert(bank.sub<.005);
console.log('Audio pitch, silence, 12 Hz response and DC rejection passed.');

// Confirm that both modules are self-contained when loaded from a Blob.
let Capture,posted;
vm.runInNewContext('('+orbitCaptureModule+')()',{
  registerProcessor:(name,ctor)=>Capture=ctor,sampleRate:48000,
  AudioWorkletProcessor:class{constructor(){this.port={postMessage:m=>posted=m}}}
});
const tap=new Capture();
for(let i=0;i<19;i++)tap.process([[new Float32Array(128).fill(1),new Float32Array(128).fill(-.5)]]);
assert.equal(posted.length,2400);assert(posted.every(v=>v===.25));
const self={postMessage:m=>posted=m};
vm.runInNewContext(OrbitNoteBank.toString()+'\n('+orbitAudioWorker+')()', {self});
self.onmessage({data:{rate:48000,profile:1,slop:.8}});
self.onmessage({data:{chunk:tone(440),skip:true,version:1}});
assert.equal(posted.data.notes.length,108);assert.equal(posted.data.bands.length,9);
console.log('Audio capture and analysis modules passed with simulated stereo input.');

function compareNative(){
  const src=fs.readFileSync(path.resolve(__dirname,'../sedonibruht-2.1.9.cpp'),'utf8');
  const grab=(a,b)=>{
    const i=src.indexOf(a),j=src.indexOf(b,i);
    assert(i>=0&&j>i);return src.slice(i,j);
  };
  // Supply synthetic 100-sample chunks at exact 480 Hz scheduler slots.
  // Start from a zero-filled ring to match the browser's immediate warmup.
  const parts=[
    '#include <array>\n#include <algorithm>\n#include <chrono>\n#include <cmath>\n#include <iostream>\n#include <numeric>\n#include <vector>\n#include <cstdint>\n#include <iomanip>\n#define BRUHT_DYN\n',
    grab('static constexpr int AUDIO_COLUMNS=','#ifndef SEDONIBRUHT_NO_SDL'),
    grab('class Microphone {','public:').replace('class Microphone','struct Microphone').replace('SDL_AudioDeviceID','int'),
    'bool drain(){return true;}\n',
    grab('bool analyzeTick(','// Owns capture and analysis'),
    grab('struct AudioVisual {','static void makeSpectrogram'),
    grab('struct AudioColorRecipe {','static void modulateAudio('),
    'int main(){std::cout<<std::setprecision(14);',
    'for(int index=0;index<4;index++){',
    ' Microphone m; m.preset=AudioPreset(index); m.bassSlop=profile(m.preset).pitchSlop; m.prepare();',
    ' m.published=65536; AudioVisual a; a.enabled=true; a.color=true;',
    ' for(int slot=1;slot<=24*20;slot++){',
    '  std::cin.read((char*)&m.ring[m.published],100*sizeof(float)); m.published+=100;',
    '  m.analyzeTick(slot,a.bands,a.notes); if(slot%24!=0)continue;',
    '  a.updateMixing(); std::cout<<"frame ";',
    '  for(double n:a.notes)std::cout<<n<<" ";for(double b:a.bands)std::cout<<b<<" ";',
    '  for(int mode=0;mode<8;mode++){a.mode=mode;std::cout<<modulateAudioPixel(0xff2fab61u,audioColorRecipe(a))<<" ";}',
    '  std::cout<<std::endl;',
    ' }',
    '} }'
  ];
  const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'orbit-audio-'));
  try{
    const exe=path.join(tmp,'reference');
    execFileSync(process.env.CXX||'g++',['-O2','-std=c++17','-x','c++','-','-o',exe],{input:parts.join('\n')});
    const test=Float32Array.from({length:48000},(_,i)=>{
      const t=i/48000;
      return .04*Math.sin(2*Math.PI*12*t)+.1*Math.sin(2*Math.PI*330*t)+.015*Math.sin(2*Math.PI*3400*t)*(i%6013<2450);
    });
    const input=Buffer.concat(Array(4).fill(Buffer.from(test.buffer)));
    const rows=execFileSync(exe,[],{input,encoding:'utf8'}).split('\n').filter(line=>line.startsWith('frame '));
    assert.equal(rows.length,80);
    let peak=0,maxChannel=0;
    for(let i=0;i<4;i++){
      const analyzer=new OrbitNoteBank(48000,i);
      for(let t=0;t<20;t++){
        const data=analyzer.process(test.subarray(2400*t,2400*t+2400));
        const values=rows[i*20+t].trim().split(' ').slice(1).map(Number);
        [...data.notes,...data.bands].forEach((x,k)=>peak=Math.max(peak,Math.abs(x-values[k])));
        for(let j=0;j<8;j++){
          const {mod}=OrbitAudio.mix(data,j,true);
          const lum=.2126*47+.7152*171+.0722*97;
          [47,171,97].forEach((c,k)=>{
            const v=Math.floor(c*mod[0]+lum*mod[1]+171*mod[k+2]);
            const expected=(values[117+j]>>((2-k)*8))&255;
            maxChannel=Math.max(maxChannel,Math.abs(v-expected));
          });
        }
      }
    }
    assert(peak<1e-5,'Native audio envelope discrepancy '+peak);
    assert(maxChannel<=1,'Native audio tint discrepancy '+maxChannel);
    console.log('Native 2.1.9 audio comparison passed for all profiles and modes, max envelope error',peak,'max channel error',maxChannel);
  }finally{fs.rmSync(tmp,{recursive:true,force:true})}
}
compareNative();

async function lifecycle(){
  let connections=[],updates=[],requests=0,stopped=0,closed=0,revoked=0,pending;
  const track={stop(){stopped++}},stream={getTracks:()=>[track]};
  const mediaDevices={getUserMedia(){requests++;return Promise.resolve(stream)}};
  const source=type=>({connect(item){connections.push([type,item.kind])},disconnect(){}});
  const draw={clearRect(){},createImageData(){return {data:new Uint8ClampedArray(468)}},putImageData(){},fillRect(){},drawImage(){},save(){},restore(){},fillText(){}};
  const canvas={getContext(){return draw}};
  class AudioContext{
    constructor(){this.sampleRate=48000;this.destination={kind:'speakers'};this.audioWorklet={addModule:async()=>{}}}
    async resume(){}
    async close(){closed++}
    createMediaStreamSource(){return source('mic')}
    createMediaElementSource(){return source('file')}
  }
  class AudioWorkletNode{
    constructor(ctx,name,options){this.kind='capture';this.port={close(){}};assert.equal(options.numberOfOutputs,0)}
  }
  class Audio{
    async play(){this.paused=false;this.onplay?.()}
    pause(){this.paused=true;this.onpause?.()}
    load(){}
    removeAttribute(){}
  }
  const sandbox={navigator:{mediaDevices},Audio,AudioContext,AudioWorkletNode,Blob,
    URL:{createObjectURL(){return 'blob:placeholder'},revokeObjectURL(){revoked++}},
    document:{createElement(){return canvas}}};
  const AudioClass=vm.runInNewContext(fs.readFileSync(require.resolve('../web/audio.js'),'utf8')+'\nOrbitAudio',sandbox);
  const audio=new AudioClass(canvas,packet=>updates.push(packet));
  const state=()=>updates.at(-1);
  audio.configure({audioColor:true,audioSpectrum:true});
  assert.equal(requests,0);assert(canvas.hidden);
  await audio.mic();
  assert.deepEqual(connections,[['mic','capture']]);assert(!canvas.hidden);
  audio.tap.port.onmessage({data:tone(440)});assert(state().level>0&&state().playing);
  audio.configure({audioProfile:3,audioSlop:2,audioNotes:false});
  audio.stop();assert.equal(stopped,1);assert.equal(closed,1);assert.equal(state().source,'off');assert(canvas.hidden);
  await audio.file({name:'drum.wav'});
  assert.deepEqual(connections.slice(1),[['file','speakers'],['file','capture']]);
  assert.equal(state().name,'drum.wav');assert(state().playing);
  await audio.toggle();assert(!state().playing);
  await audio.toggle();assert(state().playing);
  audio.element.onerror();assert(state().error);assert.equal(state().source,'off');assert.equal(closed,2);assert(revoked>=3);
  mediaDevices.getUserMedia=()=>new Promise(resolve=>{pending=resolve});
  const p=audio.mic();audio.stop();pending(stream);await p;
  assert.equal(stopped,2);assert.equal(state().source,'off');
  mediaDevices.getUserMedia=()=>Promise.reject(Object.assign(new Error('denied'),{name:'NotAllowedError'}));
  await assert.rejects(audio.mic(),/permission was denied/);
  audio.destroy();await assert.rejects(audio.mic(),/shut down/);
  console.log('Simulated input isolation, local playback, stop, permission denial and late microphone cleanup passed.');
}
lifecycle().catch(e=>{console.error(e);process.exitCode=1});

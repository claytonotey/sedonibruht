// Sedonibruht browser colour controls. The first four palette keys match 1.1
// links. Native palette indices are offset by four, with case preserved.
const OrbitColour=(()=>{
  'use strict';
  const legacy={
    lagoon:[[5,9,17],[24,74,122],[47,212,226],[255,179,83],[255,246,222]],
    iris:[[9,7,20],[62,45,140],[163,128,252],[255,116,114],[255,237,225]],
    ember:[[13,5,9],[111,24,38],[228,62,24],[255,180,52],[255,248,215]],
    silver:[[6,8,10],[55,59,64],[151,157,163],[220,224,228],[255,255,255]]
  };
  const native={
    Silver:[0xa7a7a7,0xbdbdbd,0xd5d5d5,0xebebeb,0xffffff],
    Aurora:[0x51ff9d,0x4de6cb,0x759de9,0xbb89ef,0xffdeff],
    Ember:[0x713f94,0xc44a72,0xf37a48,0xffbd59,0xfff0be],
    Abyss:[0x4c3896,0x3c65c2,0x249da6,0x88d59e,0xf0f3c4],
    'Ice fire':[0x4885dc,0x8dc5ef,0xf3eee3,0xf2a36d,0xd44b53],
    Spectrum:[0x9564ec,0x4aa7ef,0x5fe4b5,0xf3cf60,0xe45e75]
  };
  const palettes=[...Object.keys(legacy),...Object.keys(native)];
  const modes=['Mono','Palette','Relief','Spread','Relief + spread'];
  const knobs=['Hue','Contrast','Time'];
  function measures(square=false){
    return square?
      ['Visits','Early','Late','Potential mass','Spread mass','Coherent mass','Potential energy','Low potential mass','Mean potential','Potential RMS','Potential deviation','Early fraction']:
      ['Visits','Early','Late','Age mass','Age spread mass','Coherent mass','Age energy','Young age mass','Mean age','Age RMS','Age deviation','Early fraction'];
  }
  function axes(square=false){
    return square?['Density','Escape potential','Inverse time','Potential spread','Early bias']:
      ['Density','Orbit age','Inverse time','Age spread','Early age bias'];
  }
  function defaults(){
    return {palette:'lagoon',measure:0,colourAxis:1,mode:1,hue:0,contrast:128,time:0,
      exposure:1,gate:false,classicTone:false,octave:.5,knob:0,
      measureParams:null,axisWeights:null,paletteParams:null,mod:[1,0,0,0,0]};
  }
  const sat=x=>Math.min(1,Math.max(0,x));
  const luma=(r,g,b)=>.2126*r+.7152*g+.0722*b;
  const array=(a,n)=>!!a&&a.length===n&&Array.from(a).every(Number.isFinite);
  function hsv(h,s,v){
    const hue=(h-Math.floor(h))*6;
    const f=n=>v*(1-s*sat(Math.min((hue+n)%6,4-(hue+n)%6)));
    return [f(5),f(3),f(1)];
  }
  function rotate([r,g,b],angle){
    const hi=Math.max(r,g,b),d=hi-Math.min(r,g,b);
    if(!d||!angle)return [r,g,b];
    const h=(hi===r?(g-b)/d:hi===g?2+(b-r)/d:4+(r-g)/d)/6;
    return hsv(h+angle,d/hi,hi);
  }
  function stops(s){
    const p=s.paletteParams,h=(s.hue||0)/256;
    if(array(p,8)){
      return [0,.25,.5,.75,1].map(t=>{
        const a=p[0]+p[1]*(t+p[7]*t*(1-t))+h;
        const saturation=sat(p[2]+(p[3]-p[2])*t*t*(3-2*t));
        const rgb=hsv(a,saturation,1),v=luma(...rgb);
        const goal=sat(p[4]+(p[5]-p[4])*t**Math.max(.01,p[6]));
        return rgb.map(x=>sat(v>goal?x*goal/v:v<goal?x+(goal-v)/(1-v)*(1-x):x));
      });
    }
    const key=palettes.includes(s.palette)?s.palette:'lagoon';
    const raw=legacy[key]||native[key].map(x=>[x>>16,(x>>8)&255,x&255]);
    return raw.map(rgb=>rotate(rgb.map(x=>x/255),h));
  }
  const swatches=s=>stops(s).map(rgb=>'#'+rgb.map(x=>Math.round(255*x).toString(16).padStart(2,'0')).join(''));
  function random(s,name,next=Math.random){
    if(name==='measure')s.measureParams=[.65+.60*next(),-.80+1.80*next(),-.60+1.50*next(),-1.50+3*next()];
    else if(name==='palette')s.paletteParams=[next(),(next()<.5?-1:1)*(.12+.42*next()),.65+.30*next(),.20+.40*next(),.25+.17*next(),.82+.14*next(),.75+.60*next(),-.55+1.10*next()];
    else if(name==='colourAxis'){
      const dominant=Math.min(4,Math.floor(5*next())),strength=.60+.25*next();
      const a=Array.from({length:5},(_,i)=>i===dominant?0:.1+next());
      const rest=a.reduce((s,x)=>s+x,0);
      s.axisWeights=a.map((x,i)=>(next()<.5?-1:1)*(i===dominant?strength:(1-strength)*x/rest));
    }else throw RangeError('Unknown colour recipe');
    return s;
  }
  // Eleven 16-byte lanes. This is also the source of the CPU shade constants.
  function pack(f,offset,state={}){
    const s={...defaults(),...state},base=offset;
    const custom=array(s.paletteParams,8);
    const web=(!custom&&Object.hasOwn(legacy,s.palette||'lagoon'));
    const weights=array(s.axisWeights,5)?s.axisWeights:null;
    const powers=array(s.measureParams,4)?s.measureParams:null;
    const mod=array(s.mod,5)?s.mod:[1,0,0,0,0];
    const contrast=s.contrast<=128?s.contrast/128:1+(s.contrast-128)/127;
    for(const rgb of stops(s)){f.set([...rgb,1],offset);offset+=4}
    f.set([powers?12:s.measure,weights?5:s.colourAxis,s.mode,+!!s.classicTone,
       s.exposure,contrast,s.time/255,s.gate?sat(s.octave):-1,
       ...(powers||[1,0,0,0]),...(weights||[1,0,0,0,0]),web?(s.twist===0?2:1):0,...mod,
       [84,128,256,512][s.depth|0]||84],offset);
    return base+44;
  }
  function prepare(s={}){
    const f=new Float64Array(44);pack(f,0,s);
    const [measure,axis,mode,classic,exposure,contrast,time,gate]=f.subarray(20,28);
    const [web,source,lumaGain,tr,tg,tb,steps]=f.subarray(37);
    const relief=mode===2||mode===4;
    const ageTint=web===1&&axis===1&&time===0;
    const fast=ageTint&&measure===0&&mode<2&&gate<0;
    const audio=source!==1||lumaGain!==0||tr!==0||tg!==0||tb!==0;
    const conventional=Math.sqrt(steps*2);
    // For the browser's incremental exposure model a mean occupied pixel
    // carries a normalized mass of one. Per-measure scales keep a common
    // display range without a second cross-device histogram readback.
    const scale=[1,conventional,1,1/conventional,3,1,1/(steps*2),conventional,
                 1/4,1/5,1/4,48,1][measure]||1;
    const blend=Math.min(1,contrast),pal=f.subarray(0,20).map(x=>x*255);
    const bg=web?[pal[0],pal[1],pal[2]]:[0,0,0];
    // Reuse scratch words across pixels. Sample returns the same array.
    const values=new Float64Array(4);
    function sample(v,inv,sum,earlySum,squared,gain){
      if(v<=0)return values.fill(0);
      const base=(1-time)*v+time*inv;
      const mass=(1-time)*sum+time*earlySum;
      const mean=sum/v,early=inv>0?earlySum/inv:mean;
      const deviation=Math.sqrt(Math.max(0,squared/v-mean*mean));
      const potential=base>0?mass/base:mean,spread=deviation/(1+mean+deviation);
      let density;
      switch(measure){
        case 1:density=inv;break;
        case 2:density=Math.max(0,v-inv);break;
        case 3:density=mass;break;
        case 4:density=v*spread;break;
        case 5:density=v*(1-spread);break;
        case 6:density=squared;break;
        case 7:density=v/(1+mean);break;
        case 8:density=mean;break;
        case 9:density=Math.sqrt(Math.max(0,squared/v));break;
        case 10:density=deviation;break;
        case 11:density=sat(inv/v);break;
        case 12:{
          const p=f[28]*Math.log2(Math.max(1e-30,base*gain))+f[29]*Math.log2(1+potential)+
            f[30]*Math.log2(Math.max(1/4096,sat(inv/v)))+f[31]*spread;
          density=base>0?2**Math.max(-40,Math.min(40,p)):0;
          break;
        }
        default:density=base;break;
      }
      if(measure<8)density*=gain;
      let coord;
      switch(axis){
        case 0:coord=Math.log2(1+density*4096)/48;break;
        case 1:coord=Math.log1p(potential)/8.31776617;break;
        case 2:coord=Math.log1p(96*inv/v)/4.57471098;break;
        case 3:coord=spread;break;
        case 4:coord=.5+.5*(early-mean)/(1+mean+early);break;
        default:coord=.5+f[32]*(sat(Math.log2(1+density*4096)/48)-.5)
          +f[33]*(sat(Math.log1p(potential)/8.31776617)-.5)
          +f[34]*(sat(Math.log1p(96*inv/v)/4.57471098)-.5)
          +f[35]*(sat(spread)-.5)+f[36]*(sat(.5+.5*(early-mean)/(1+mean+early))-.5);
      }
      values[0]=density;values[1]=sat(coord);values[2]=potential;values[3]=spread;
      return values;
    }
    // The common case has no per-pixel logarithms or trigonometry. Keep it
    // separate so the worker can inline this even with the full colour stack.
    function veil(p,i,v,age,_a,_b,_c,_d,gain){
      p[i+3]=255;
      if(!(v>0)){p[i]=pal[0];p[i+1]=pal[1];p[i+2]=pal[2];return}
      const strength=v*gain,f2=strength*strength,t=sat(3.6*(age/v-.38));
      const lift=f2/(f2+1.8),core=f2/(f2+15),glow=f2/(f2+160);
      const a=1-lift,h=lift-core,c=(core-glow)*(1-t),d=(core-glow)*t;
      p[i]=exposure*(a*pal[0]+h*pal[4]+c*pal[8]+d*pal[12]+glow*pal[16]);
      p[i+1]=exposure*(a*pal[1]+h*pal[5]+c*pal[9]+d*pal[13]+glow*pal[17]);
      p[i+2]=exposure*(a*pal[2]+h*pal[6]+c*pal[10]+d*pal[14]+glow*pal[18]);
    }
    function pixel(p,i,v,age,inv,sum,earlySum,squared,gain,gradient=0){
      p[i+3]=255;
      if(!(v>0)){p[i]=bg[0];p[i+1]=bg[1];p[i+2]=bg[2];return}
      let strength,coord,lum=exposure;
      if(fast){strength=v*gain;coord=0}
      else{
        sample(v,inv,sum,earlySum,squared,gain);
        strength=values[0]*scale;
        coord=values[1];
        // Calibrate coordinate ranges against the chosen finite step horizon.
        if(axis===0)coord=(48*coord-5)/12;
        else if(axis===1)coord=(8.31776617*coord-1)/Math.log(steps*.75);
        else if(axis===2)coord=(coord-.12)*1.55;
        else if(axis===3)coord*=2.5;
        else if(axis===4)coord=.5+2.4*(coord-.42);
        if(relief)lum*=1+contrast*Math.max(-.35,Math.min(.35,gradient))*Math.min(1,strength/.25);
        if(mode>=3)lum*=1+.35*contrast*values[3];
        if(gate>=0){const z=(Math.log1p(values[2])/8.31776617-gate)/.18;lum*=.22+.78*Math.exp(-.5*z*z)}
      }
      if(ageTint)coord=sat(3.6*(age/v-.38));
      const t=sat(.5+contrast*(coord-.5));
      let r,g,b;
      if(web){
        const f2=strength*strength;
        const lift=f2/(f2+1.8),core=f2/(f2+15),glow=f2/(f2+160);
        const a=1-lift,h=lift-core,c=(core-glow)*(1-t),d=(core-glow)*t;
        r=a*pal[0]+h*pal[4]+c*pal[8]+d*pal[12]+glow*pal[16];
        g=a*pal[1]+h*pal[5]+c*pal[9]+d*pal[13]+glow*pal[17];
        b=a*pal[2]+h*pal[6]+c*pal[10]+d*pal[14]+glow*pal[18];
        if(classic)lum*=Math.asinh(3*sat(strength/6))/1.81844646;
      }else{
        const x=sat(strength/64);
        lum*=classic?Math.asinh(3*x)/1.81844646:Math.pow(Math.log1p(60*x)/4.11087386,.82);
        const pos=t*4,k=Math.min(3,Math.floor(pos)),w=pos-k,o=k*4;
        r=pal[o]+w*(pal[o+4]-pal[o]);
        g=pal[o+1]+w*(pal[o+5]-pal[o+1]);
        b=pal[o+2]+w*(pal[o+6]-pal[o+2]);
      }
      if(mode===0){r=g=b=web?luma(r,g,b):255}
      else if(blend<1){
        const gray=luma(r,g,b)*(1-blend);
        r=gray+blend*r;g=gray+blend*g;b=gray+blend*b;
      }
      if(audio){
        const y=luma(r,g,b)*lumaGain,peak=Math.max(r,g,b);
        r=source*r+y+peak*tr;g=source*g+y+peak*tg;b=source*b+y+peak*tb;
      }
      p[i]=lum*r;p[i+1]=lum*g;p[i+2]=lum*b;
    }
    const direct=fast&&mode===1&&!classic&&!audio&&contrast===1;
    return {fast,relief,pixel:direct?veil:pixel,sample};
  }
  return {legacy,palettes,modes,knobs,axes,measures,defaults,random,pack,swatches,prepare};
})();
if(typeof module!=='undefined')module.exports=OrbitColour;


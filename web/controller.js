function clearDevice(){
  if(journey?.filming)journey.video(()=>accelerator?gpuCanvas:canvas,HZ);
  if(accelerator){accelerator.stop();accelerator=null}
  else if(worker?.terminate)worker.terminate();
  worker=null;executor=null;
  if(deviceRef){deviceRef.destroy();deviceRef=null}
  resetSizing();
  $('video').disabled=true;
}
function cpu(reason){
  clearDevice();failed=false;
  $('where').textContent='CPU';$('hardware').textContent=reason+' '+defaultInfo;
  $('save').disabled=true;$('replay').disabled=$('test').disabled=true;
  canvas.classList.remove('front');gpuCanvas.hidden=true;
  const fail=()=>{failed=true;$('msg').hidden=false;$('msg').textContent='The CPU worker could not start. Open this file in a browser with Web Workers enabled.'};
  try{
    const url=URL.createObjectURL(new Blob([$('worker-source').textContent],{type:'text/javascript'}));
    const w=new Worker(url);worker=w;URL.revokeObjectURL(url);
    w.onmessage=e=>{if(worker===w)showFrame(e.data,false)};
    w.onerror=()=>{if(worker===w)fail()};beginView();
  }catch{fail()}
}
function fallback(n,e){
  if(deviceSession!==n)return;
  ++deviceSession;
  const reason=String(e?.message||e||'Device unavailable').slice(0,380);
  $('report').textContent='WebGPU checks unavailable. '+reason;
  cpu('Using the CPU worker. '+reason);
}
async function selectRenderer(){
  const n=++deviceSession;
  clearDevice();failed=false;$('replay').disabled=$('test').disabled=true;$('save').disabled=true;
  $('msg').hidden=false;$('msg').textContent='Preparing the view…';
  if($('device').value==='cpu'){
    $('report').textContent='Select Auto to run WebGPU checks.';
    cpu('CPU worker selected.');return;
  }
  $('where').textContent='Auto';$('hardware').textContent='Checking WebGPU…';
  try{
    const pending=SpiralGPU.connect();
    const {device,label,software}=await pending;
    if(n!==deviceSession){device.destroy();return}
    deviceRef=device;
    device.lost.then(info=>fallback(n,info.message||'WebGPU device lost.'));
    device.addEventListener('uncapturederror',e=>{e.preventDefault();fallback(n,e.error)});
    const exec=new SpiralGPU.Executor(device,kernelRegistry);
    const gpu=new OrbitGPU(device,gpuCanvas,f=>{if(n===deviceSession)showFrame(f,true)},e=>fallback(n,e));
    const [result]=await Promise.all([exec.verify('sedonibruht'),gpu.init(renderCode)]);
    if(n!==deviceSession)return;
    executor=exec;accelerator=gpu;worker=gpu;
    $('where').textContent=software?'WebGPU · software':'WebGPU';
    $('hardware').textContent=label+' · '+defaultInfo;
    $('report').textContent='Sedonibruht passed · '+result.count+' coordinates. Test all five kernels to check the other apps on this device.';
    $('replay').disabled=$('test').disabled=false;
    gpuCanvas.hidden=false;
    beginView();
    if(new URLSearchParams(location.search).has('checks'))checkKernels();
  }catch(e){fallback(n,e)}
}
const kernelLabels={'sedonibruht':'Sedonibruht · orbit step','sbsms':'SBSMSLive · FFT','reelsort':'ReelSort · motion blend','galaxy':'Galaxy · nearby forces','galaxy/m2l':'Galaxy · M2L'};
async function checkKernels(){
  const exec=executor;
  if(!exec)return;
  $('replay').disabled=$('test').disabled=true;$('report').textContent='Running on this adapter…';
  const report=[];
  for(const [key,label] of Object.entries(kernelLabels)){
    try{
      const {peak,count}=await exec.verify(key);
      report.push('Pass · '+label+' · '+count+' values, max error '+peak.toExponential(2));
    }catch(e){report.push('Failed · '+label+' · '+String(e.message||e).slice(0,340))}
    if(exec!==executor)return;
    $('report').textContent=report.join('\n');
  }
  $('replay').disabled=$('test').disabled=false;
}
async function checkCapture(){
  const exec=executor,file=$('capture').files[0];
  $('capture').value='';
  if(!exec||!file)return;
  $('replay').disabled=$('test').disabled=true;
  $('report').textContent='Validating the Galaxy capture locally…';
  try{
    if(file.size>32*1024*1024)throw Error('Select a capture of at most 32 MiB.');
    const v=JSON.parse(await file.text());
    if(exec!==executor)return;
    validateGalaxyVector(v?.name,v);
    const {count,peak}=await exec.verify(v.name,v,true);
    if(exec===executor)$('report').textContent='Pass · '+kernelLabels[v.name]+' · '+count+' values, max absolute error '+peak.toExponential(2);
  }catch(e){
    if(exec===executor)$('report').textContent='Failed · '+String(e.message||e).slice(0,320);
  }finally{
    if(exec===executor)$('replay').disabled=$('test').disabled=false;
  }
}
function initRenderer(){
  $('save').disabled=$('video').disabled=true;
  if(!$('home').hidden){$('source').hidden=false;$('source').href='sedonibruht-2.1.9.cpp'}
  const el=$('device');
  try{if(localStorage.getItem('sedonibruht.device')==='cpu')el.value='cpu'}catch{}
  el.onchange=()=>{
    try{localStorage.setItem('sedonibruht.device',el.value)}catch{}
    selectRenderer();
  };
  $('capture').onchange=checkCapture;
  $('test').disabled=$('replay').disabled=true;
  if(new URLSearchParams(location.search).has('checks'))showPanel('system',true);
  selectRenderer();
}

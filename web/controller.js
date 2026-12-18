function clearDevice(){
  if(journey?.filming)journey.video(()=>accelerator?gpuCanvas:canvas,HZ);
  if(accelerator){accelerator.stop();accelerator=null}
  else if(worker?.terminate)worker.terminate();
  worker=null;
  if(deviceRef){deviceRef.destroy();deviceRef=null}
  resetSizing();
  $('video').disabled=true;
}
function cpu(reason){
  clearDevice();failed=false;
  $('where').textContent='CPU';$('hardware').textContent=reason+' '+defaultInfo;
  $('save').disabled=true;$('test').disabled=true;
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
  clearDevice();failed=false;$('test').disabled=true;$('save').disabled=true;
  $('msg').hidden=false;$('msg').textContent='Preparing the view…';
  if($('device').value==='cpu'){
    $('report').textContent='Select Auto to run WebGPU checks.';
    cpu('CPU worker selected.');return;
  }
  $('where').textContent='Auto';$('hardware').textContent='Checking WebGPU…';
  try{
    const pending=OrbitDevice.connect();
    const {device,label,software}=await pending;
    if(n!==deviceSession){device.destroy();return}
    deviceRef=device;
    device.lost.then(info=>fallback(n,info.message||'WebGPU device lost.'));
    device.addEventListener('uncapturederror',e=>{e.preventDefault();fallback(n,e.error)});
    const gpu=new OrbitGPU(device,gpuCanvas,f=>{if(n===deviceSession)showFrame(f,true)},e=>fallback(n,e));
    const [result]=await Promise.all([OrbitDevice.verify(device,orbitCode,orbitVector),gpu.init(renderCode)]);
    if(n!==deviceSession)return;
    accelerator=gpu;worker=gpu;
    $('where').textContent=software?'WebGPU · software':'WebGPU';
    $('hardware').textContent=label+' · '+defaultInfo;
    showOrbitResult(result);
    $('test').disabled=false;
    gpuCanvas.hidden=false;
    beginView();
  }catch(e){fallback(n,e)}
}
function showOrbitResult({count,peak}){
  $('report').textContent='Passed · '+count+' coordinates · max error '+peak.toExponential(2);
}
async function checkOrbit(){
  const device=deviceRef;
  if(!device||!accelerator)return;
  $('test').disabled=true;
  $('report').textContent='Testing the orbit step…';
  try{
    const result=await OrbitDevice.verify(device,orbitCode,orbitVector);
    if(device===deviceRef)showOrbitResult(result);
  }catch(e){
    if(device===deviceRef)$('report').textContent='Failed · '+String(e.message||e).slice(0,340);
  }finally{
    if(device===deviceRef)$('test').disabled=false;
  }
}
function initRenderer(){
  $('save').disabled=$('video').disabled=true;
  const el=$('device');
  try{if(localStorage.getItem('sedonibruht.device')==='cpu')el.value='cpu'}catch{}
  el.onchange=()=>{
    try{localStorage.setItem('sedonibruht.device',el.value)}catch{}
    selectRenderer();
  };
  $('test').disabled=true;
  if(new URLSearchParams(location.search).has('checks'))showPanel('system',true);
  selectRenderer();
}

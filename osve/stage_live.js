const $ = id => document.getElementById(id);
const source = $('source-video'), canvas = $('live-canvas'), ctx = canvas.getContext('2d');
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
let config, selected, ready = false, loading = false, sequence = 0;
let desired = null, active = null, candidate = null, base = null, pumping = false;
let showOriginal = false, lastDraw = '', lastMediaTime = 0, displayed = 'Original';
const chunkEstimates = new Map();
const traceView=new StageTraceView();window.traceView=traceView;
document.fonts.ready.then(()=>traceView.schedule());
window.editHistory = [];
window.liveDiagnostics = {painted:0, underruns:0, applied:[], cancellations:[]};

async function api(path, options={}) {
  const response = await fetch(path, {...options, signal:AbortSignal.timeout(15000)});
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(typeof data.detail === 'string' ? data.detail : 'Please check the input.');
    error.status = response.status;
    throw error;
  }
  return data;
}
const post = (path, body={}) => api(path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
function status(text, error=false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', error);
}
function release(bank) {
  if (!bank) return;
  for (const bitmap of bank.bitmaps.values()) bitmap.close();
  bank.bitmaps.clear(); bank.frames.clear();
}
function updateControls() {
  for (const control of document.querySelectorAll('.example,#upload-button,#source-prompt,#window,#stride,#include-preparation,#temporal-stabilization')) control.disabled = loading;
  $('run').disabled = !ready || loading;
  $('target-prompt').disabled = !ready || loading;
  $('playback').disabled = !selected || loading;
  $('original').disabled = !selected || loading;
}
function setStrideChoices(value) {
  const windowSize = Number($('window').value);
  $('stride').replaceChildren();
  for (let stride = 1; stride < windowSize; stride += 2) {
    $('stride').add(new Option(String(stride), String(stride)));
  }
  $('stride').value = String(value || windowSize - 2);
}
const estimateKey = request => `${request.window}:${request.stride}:${request.guidance}:${request.temporalStabilization}`;
function pipeline(stage='ready') {traceView.stage=stage;traceView.schedule();}
function saveTiming(bank) {
  if (!bank.id) return;
  post(`/api/jobs/${bank.id}/live-timing`, {
    first_change_seconds:bank.record.first_change_seconds,
    all_frames_seconds:bank.record.all_frames_seconds,
    first_chunk_seconds:bank.record.first_chunk_seconds,
    superseded:bank.seq !== sequence,
    painted_frames:bank.record.painted_frames,
  }).catch(() => {});
}
function cancelActive() {
  if (active?.id && !active.cancelSent) {
    active.cancelSent = true;
    window.liveDiagnostics.cancellations.push(active.id);
    post(`/api/jobs/${active.id}/cancel`).catch(() => {});
  }
}
function invalidate() {
  traceView.cancel();
  sequence++; desired = null;
  cancelActive(); candidate = null;
  $('download').hidden = true;
  $('elapsed').textContent = '—'; $('first-time').textContent = '—';
  lastDraw = '';
}
function frameIndex(mediaTime) {
  return Math.min(selected.frames-1, Math.floor((mediaTime % (selected.frames/selected.fps))*selected.fps + 0.001));
}
function drawFrame(mediaTime) {
  if (!selected || source.readyState < 2) return;
  const index = frameIndex(mediaTime);
  const current = candidate && candidate.seq === sequence ? candidate : null;
  let bank = !showOriginal ? current || base : null;
  if (current && !showOriginal && current.record.first_change_seconds === null) {
    // Start at the front of the arriving segment. Its remaining frames cover
    // generation of the next segment, so the source playhead never resets.
    let ahead = 0;
    while (ahead < selected.frames && current.frames.has((index+ahead)%selected.frames)) ahead++;
    const remainingChunks = Math.ceil((selected.frames-current.frames.size)/current.stride);
    const nextExpected = Math.max(0, current.chunkSeconds - (performance.now()-current.lastChunkAt)/1000);
    // If generation is slower than playback, also cover the accumulated deficit
    // of later windows before switching away from the previous complete edit.
    const bufferSeconds = nextExpected + Math.max(0, (remainingChunks-1)*(current.chunkSeconds-current.stride/selected.fps)) + .18;
    if (!current.frames.has(index) || (!source.paused && current.frames.size < selected.frames && ahead/selected.fps < bufferSeconds)) bank = base;
  }
  if (bank && !bank.frames.has(index)) {
    if (bank.record.first_change_seconds !== null) {
      if (bank.missingIndex !== index) { window.liveDiagnostics.underruns++; bank.missingIndex = index; }
      $('result-badge').textContent = 'Waiting for generated frames';
      return;
    }
    bank = base;
  }
  const key = `${bank?.id || 'source'}:${index}:${showOriginal}`;
  if (key === lastDraw) return;
  if (bank) {
    const frame = bank.frames.get(index);
    if (!frame) return;
    ctx.drawImage(frame.bitmap, frame.x, frame.y, frame.width, frame.height, 0, 0, 512, 512);
    displayed = bank.target;
    bank.record.painted_frames++;
    if (bank.record.first_change_seconds === null) {
      bank.record.first_change_seconds = (performance.now()-bank.requestedAt)/1000;
      bank.record.source_time_at_first_change = mediaTime;
      $('elapsed').textContent = bank.record.first_change_seconds.toFixed(2);
      window.liveDiagnostics.applied.push({id:bank.id, target:bank.target, seconds:bank.record.first_change_seconds});
      saveTiming(bank);
    }
    $('result-badge').textContent = bank.frames.size < selected.frames ? 'Live update arriving' : (bank.temporalStabilization ? 'Edited · stabilized' : 'Edited');
  } else {
    ctx.drawImage(source,0,0,512,512);
    displayed = 'Original';
    $('result-badge').textContent = showOriginal ? 'Original comparison' : 'Original · ready to edit';
  }
  $('result-label').textContent = displayed;
  lastDraw = key;
  window.liveDiagnostics.painted++;
}
function animation() {
  const waiting = desired || (active?.seq === sequence ? active : null);
  if (waiting && (!active || active.seq !== sequence || active.record.first_change_seconds === null)) {
    $('elapsed').textContent = ((performance.now()-waiting.requestedAt)/1000).toFixed(2);
  }
  drawFrame(source.paused ? source.currentTime : lastMediaTime);
  requestAnimationFrame(animation);
}
if ('requestVideoFrameCallback' in source) {
  const frame = (_, metadata) => {lastMediaTime=metadata.mediaTime; drawFrame(lastMediaTime); source.requestVideoFrameCallback(frame);};
  source.requestVideoFrameCallback(frame);
} else source.addEventListener('timeupdate', () => {lastMediaTime=source.currentTime;});
requestAnimationFrame(animation);

function waitVideo(url) {
  return new Promise((resolve,reject) => {
    const clean=()=>{clearTimeout(timer);source.removeEventListener('canplay',done);source.removeEventListener('error',fail);};
    const done=()=>{clean();resolve();};
    const fail=()=>{clean();reject(new Error('The source video could not be loaded.'));};
    const timer=setTimeout(fail,15000);
    source.addEventListener('canplay',done);source.addEventListener('error',fail);
    source.src=url;source.load();
  });
}
async function play() {
  try {await source.play();$('playback').textContent='Pause';}
  catch (_) {$('playback').textContent='Play';}
}
function makeSuggestions(example) {
  $('suggestions').replaceChildren();
  for (const preset of example.presets || []) {
    const button=document.createElement('button');button.type='button';button.className='chip';
    button.textContent=preset.label;button.title=preset.prompt;
    button.onclick=()=>{$('target-prompt').value=preset.prompt;requestChange(true);};
    $('suggestions').append(button);
  }
}
async function selectExample(example) {
  if (loading) return;
  invalidate(); release(base); base=null;
  loading=true;selected=example;showOriginal=false;
  $('original').setAttribute('aria-pressed','false');updateControls();
  try {
    for (const el of document.querySelectorAll('.example')) el.setAttribute('aria-pressed',String(el.dataset.id===example.id));
    $('source-prompt').value=example.source_prompt;
    $('target-prompt').value=example.presets?.[0]?.prompt || '';
    $('clip-info').textContent=`${(example.frames/example.fps).toFixed(1)} s loop`;
    $('result-label').textContent='Original';
    makeSuggestions(example);
    traceView.select(example);
    await waitVideo(example.url);lastMediaTime=0;lastDraw='';await play();
    $('source-note').textContent='Looping source · each prompt runs live · source analysis reused when available';
    status('Type a change, or try a suggestion. The video keeps playing.');
  } catch(e) {status(e.message,true);}
  finally {loading=false;updateControls();}
}
function requestChange(immediate=false) {
  if (!ready || loading || !selected) return;
  invalidate();showOriginal=false;$('original').setAttribute('aria-pressed','false');
  const target=$('target-prompt').value.trim(),sourcePrompt=$('source-prompt').value.trim();
  if (!target || !sourcePrompt) {status('Describe the source and the change you want.');return;}
  const preset=selected.presets?.find(p=>p.prompt===target);
  const now=performance.now();
  desired={seq:sequence,target,sourcePrompt,inputId:selected.id,requestedAt:now,due:now+(immediate?0:350),
    guidance:preset?.guidance || selected.guidance || 1,window:Number($('window').value),stride:Number($('stride').value),
    reuseSource:!$('include-preparation').checked,temporalStabilization:$('temporal-stabilization').checked};
  traceView.start(desired);
  status(immediate?'Applying your change…':'Updates when you pause typing…');
  pump();
}
async function receiveChunk(bank,chunk) {
  if (bank.loaded.has(chunk.index)) return;
  bank.loaded.add(chunk.index);
  const response=await fetch(chunk.url,{signal:AbortSignal.timeout(15000)});
  if (!response.ok) throw new Error('A preview segment could not be loaded. Try again.');
  const bitmap=await createImageBitmap(await response.blob());
  if (bank.seq!==sequence) {bitmap.close();return;}
  bank.bitmaps.set(chunk.index,bitmap);
  chunk.frames.forEach((index,j)=>bank.frames.set(index,{bitmap,x:(j%chunk.columns)*chunk.width,
    y:Math.floor(j/chunk.columns)*chunk.height,width:chunk.width,height:chunk.height}));
  if (bank.record.first_chunk_seconds===null) {
    bank.firstChunkAt=performance.now();
    bank.record.first_chunk_seconds=(bank.firstChunkAt-bank.requestedAt)/1000;
    bank.firstSeconds=(bank.firstChunkAt-bank.sentAt)/1000;
  } else if (bank.lastReadySeconds !== undefined && chunk.frames.length===bank.stride) {
    const measured=Math.max(.04,chunk.ready_seconds-bank.lastReadySeconds);
    bank.chunkSeconds=.6*bank.chunkSeconds+.4*measured;
    chunkEstimates.set(estimateKey(bank),{first:bank.firstSeconds,step:bank.chunkSeconds});
  }
  bank.lastReadySeconds=chunk.ready_seconds;
  bank.lastChunkAt=performance.now();
  if (bank.frames.size===selected.frames && bank.record.all_frames_seconds===null) {
    bank.record.all_frames_seconds=(performance.now()-bank.requestedAt)/1000;
    $('first-time').textContent=bank.record.all_frames_seconds.toFixed(2);
  }
  candidate=bank;
  drawFrame(source.paused?source.currentTime:lastMediaTime);
}
async function perform(request) {
  const bank={...request,id:null,frames:new Map(),bitmaps:new Map(),loaded:new Set(),cancelSent:false,firstChunkAt:Infinity,
    record:{target:request.target,input_id:request.inputId,window:request.window,stride:request.stride,temporal_stabilization:request.temporalStabilization,first_change_seconds:null,first_chunk_seconds:null,
      all_frames_seconds:null,painted_frames:0,state:'starting'}};
  active=bank;
  try {
    let created;
    while (request.seq===sequence) {
      try {
        // Generate frames just ahead of the continuously playing source.
        const fallback=(.02+.010*request.window+.020*request.stride+.00035*request.window**2)*(request.guidance>1 ? 1.3 : 1);
        const estimate=chunkEstimates.get(estimateKey(request)) || {first:fallback+.10,step:fallback};
        bank.chunkSeconds=estimate.step;
        const segmentDuration=request.stride/selected.fps;
        const remainingChunks=Math.ceil(selected.frames/request.stride)-1;
        const lead=estimate.first+Math.max(0,remainingChunks*(estimate.step-segmentDuration))+.22;
        const startFrame=Math.floor((source.currentTime+(source.paused?0:lead))*selected.fps)%selected.frames;
        bank.sentAt=performance.now();
        created=await post('/api/edit',{input_id:request.inputId,target_prompt:request.target,
          source_prompt:request.sourcePrompt,window:request.window,stride:request.stride,reuse_source:request.reuseSource,
          progressive:true,start_frame:startFrame,guidance:request.guidance,temporal_stabilization:request.temporalStabilization});
        break;
      } catch(e) {if(e.status!==409)throw e;status('Finishing the previous window…');await sleep(80);}
      if(performance.now()-request.requestedAt>30000)throw new Error('The editor is busy. Please try again.');
    }
    if (!created) return;
    bank.id=created.id;bank.record.id=bank.id;
    if (request.seq!==sequence) cancelActive();
    for (;;) {
      const result=await api('/api/jobs/'+bank.id);
      if (request.seq===sequence) {
        for (const chunk of result.chunks || []) await receiveChunk(bank,chunk);
        traceView.update(result,bank);
        if (result.stage==='Preparing source')status('Analyzing this source… playback continues.');
        else status(`Applying “${request.target}” · ${bank.frames.size} / ${result.frames_total} frames`);
      }
      if(result.state==='failed')throw new Error(result.error);
      if(result.state==='cancelled' || result.state==='done') {
        bank.record.state=result.state;bank.record.output_url=result.output_url;
        bank.record.backend_seconds=result.backend_seconds;bank.record.superseded=request.seq!==sequence;
        if(result.state==='done' && request.seq===sequence) {
          if(request.sourcePrompt===selected.source_prompt)selected.prepared=true;
          if(bank.frames.size!==selected.frames)throw new Error('Some preview frames are missing. Please retry.');
          const previous=base;base=bank;candidate=null;if(previous!==bank)release(previous);
          drawFrame(source.paused?source.currentTime:lastMediaTime);
          $('download').href=result.output_url;$('download').hidden=false;
          status('Keep typing or choose another look. Playback stays continuous.');
        }
        window.editHistory.push(bank.record);saveTiming(bank);break;
      }
      if(performance.now()-request.requestedAt>180000)throw new Error('The edit is taking too long. Please retry.');
      await sleep(65);
    }
  } catch(e) {
    if(request.seq===sequence){status(e.message,true);pipeline('error');}
    cancelActive();
  } finally {
    if(candidate===bank)candidate=null;
    if(base!==bank)release(bank);
    if(active===bank)active=null;
  }
}
async function pump() {
  if(pumping)return;pumping=true;
  try {
    while(desired) {
      if(performance.now()<desired.due){await sleep(40);continue;}
      const request=desired;desired=null;
      if(request.seq===sequence)await perform(request);
    }
  } finally {pumping=false;}
}
$('edit-form').onsubmit=e=>{e.preventDefault();requestChange(true);$('pipeline').scrollIntoView({block:'nearest',behavior:'smooth'});};
$('target-prompt').oninput=e=>{if(!e.isComposing)requestChange();};
$('target-prompt').oncompositionend=()=>requestChange();
$('window').onchange=()=>{setStrideChoices();requestChange(true);};
$('stride').onchange=()=>requestChange(true);
$('temporal-stabilization').onchange=()=>requestChange(true);
$('include-preparation').onchange=()=>pipeline('ready',!$('include-preparation').checked && selected?.prepared && $('source-prompt').value.trim()===selected.source_prompt);
$('source-prompt').oninput=()=>pipeline('ready',!$('include-preparation').checked && selected?.prepared && $('source-prompt').value.trim()===selected.source_prompt);
$('playback').onclick=()=>{if(source.paused)play();else{source.pause();$('playback').textContent='Play';}};
$('original').onclick=()=>{showOriginal=!showOriginal;$('original').setAttribute('aria-pressed',String(showOriginal));lastDraw='';drawFrame(lastMediaTime);};
$('upload-button').onclick=()=>$('upload').click();
$('upload').onchange=async()=>{
  const file=$('upload').files[0];if(!file)return;
  if(file.size>64*1024*1024){status('Choose a video smaller than 64 MB.',true);return;}
  invalidate();loading=true;updateControls();
  try {
    status('Loading your video…');const body=new FormData();body.append('video',file);
    const result=await api('/api/upload',{method:'POST',body});loading=false;
    await selectExample({...result,source_prompt:'',presets:[]});
    document.querySelector('details').open=true;$('source-prompt').focus();
    status('Describe the original in Options, then type your change.');
  } catch(e) {status(e.message,true);}
  finally {loading=false;updateControls();$('upload').value='';}
};
api('/api/config').then(async data=>{
  config=data;ready=data.ready;
  $('window').replaceChildren(...data.window_choices.map(value=>new Option(String(value),String(value))));
  $('window').value=String(data.window);setStrideChoices(data.stride);
  for(const example of data.examples) {
    const button=document.createElement('button');button.className='example';button.dataset.id=example.id;
    button.setAttribute('aria-pressed','false');
    const img=document.createElement('img');img.src=example.poster_url;img.alt='';
    const text=document.createElement('span'),title=document.createElement('strong'),detail=document.createElement('small');
    title.textContent=example.title;detail.textContent=example.subtitle;text.append(title,detail);button.append(img,text);
    button.onclick=()=>selectExample(example);$('examples').append(button);
  }
  $('connection').textContent=ready?'Updates as you type':'Model loading';
  await selectExample(data.examples.find(e=>e.id===data.default_id)||data.examples[0]);
}).catch(e=>{status(e.message,true);$('connection').textContent='Disconnected';});

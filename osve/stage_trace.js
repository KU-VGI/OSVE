// Display real source/noise atlases and the exact windows reported by the GPU.
class StageTraceView {
  constructor() {
    this.canvas=document.getElementById('trace-canvas');
    this.ctx=this.canvas.getContext('2d');
    this.assetCache=new Map();this.assets=null;this.preview=null;this.assetToken=0;
    this.trace=null;this.bank=null;this.result=null;this.request=null;
    this.index=0;this.offset=0;this.camera=0;this.replay=null;this.raf=0;
    this.stage='ready';this.seenWindows=new Set();this.lastSnapshot={};
    this.button=document.getElementById('trace-replay');
    this.slider=document.getElementById('trace-step');
    this.button.onclick=()=>this.replay&&!this.replay.paused?this.stopReplay():this.startReplay();
    this.slider.oninput=()=>{
      this.stopReplay();this.replay={index:Number(this.slider.value),phase:1,paused:true};
      this.index=this.replay.index;this.schedule();
    };
    this.draw();
  }
  async loadPreview(preview) {
    if (!preview || preview.id===this.preview?.id) return;
    const token=++this.assetToken;this.preview=preview;this.assets=null;
    try {
      let assets=this.assetCache.get(preview.id);
      if(!assets){
        const load=async url=>{const img=new Image();img.src=url;await img.decode();return img;};
        const [source,noise]=await Promise.all([load(preview.source_url),load(preview.noise_url)]);
        assets={source,noise};this.assetCache.set(preview.id,assets);
      }
      if(token!==this.assetToken)return;
      this.assets=assets;this.schedule();
    } catch(e) {
      if(token===this.assetToken){
        document.getElementById('trace-detail').textContent='Frame visualization could not load. Editing remains available.';
        this.preview=null;
      }
    }
  }
  select(example) {
    this.cancel();this.assetToken++;this.assets=null;this.preview=null;
    this.example=example;this.trace=null;this.result=null;this.request=null;
    this.offset=0;this.camera=0;this.stage='ready';
    this.loadPreview(example.preview);this.schedule();
  }
  cancel() {
    this.stopReplay();this.bank=null;this.trace=null;this.result=null;
    this.button.disabled=true;this.slider.disabled=true;this.seenWindows.clear();
    this.schedule();
  }
  start(request) {
    this.cancel();this.request=request;this.index=0;this.offset=0;this.camera=0;
    this.stage='starting';
    if(!request.reuseSource || request.sourcePrompt!==this.example?.source_prompt){
      this.assetToken++;this.assets=null;this.preview=null;
    }
    this.schedule();
  }
  update(result,bank) {
    this.result=result;this.bank=bank;
    if(result.trace)this.trace=result.trace;
    if(result.preview)this.loadPreview(result.preview);
    this.stage=result.state==='done'?'done':result.stage==='Preparing source'?'preparing'
      :result.stage==='Preparing motion'?'motion':result.stage==='Editing'?'editing':result.stage==='Making video playable'?'exporting':'starting';
    if(Number.isInteger(result.active_window)){
      this.index=result.active_window;this.seenWindows.add(this.index);
    }
    const complete=result.state==='done';
    this.button.disabled=!complete;this.slider.disabled=!complete;
    this.slider.max=String(Math.max(0,(this.trace?.windows.length||1)-1));
    if(!this.replay)this.slider.value=String(this.index);
    this.schedule();
  }
  startReplay() {
    if(!this.trace?.windows.length || this.result?.state!=='done')return;
    this.replay={started:performance.now(),index:0,phase:0,cycle:0,paused:false};
    this.index=0;this.offset=0;this.camera=0;
    this.button.textContent='Stop replay';this.schedule();
  }
  stopReplay() {
    this.replay=null;this.button.textContent='Replay slowly';
    if(this.result?.active_window!==undefined)this.index=this.result.active_window;
    this.schedule();
  }
  schedule() {
    if(!this.raf)this.raf=requestAnimationFrame(()=>{this.raf=0;this.draw();});
  }
  atlas(kind,frame,x,y,size) {
    if(!this.assets || !this.preview)return;
    const p=this.preview;
    this.ctx.drawImage(this.assets[kind],(frame%p.columns)*p.tile_size,Math.floor(frame/p.columns)*p.tile_size,
      p.tile_size,p.tile_size,x,y,size,size);
  }
  draw() {
    const c=this.ctx;c.setTransform(2,0,0,2,0,0);c.clearRect(0,0,960,300);
    const font=(n=12,bold=false)=>{c.font=`${bold?'600 ':''}${n}px "OSVE Sans",sans-serif`;};
    const label=(text,x,y,color='#637267',n=12,bold=false)=>{font(n,bold);c.fillStyle=color;c.fillText(text,x,y);};
    const line=(x1,y1,x2,y2,color='#c4cec5')=>{c.strokeStyle=color;c.lineWidth=1;c.beginPath();c.moveTo(x1,y1);c.lineTo(x2,y2);c.stroke();};
    const arrow=(x,y1,y2,color)=>{line(x,y1,x,y2,color);line(x-3,y2-3,x,y2,color);line(x+3,y2-3,x,y2,color);};
    if(this.replay && !this.replay.paused){
      const progress=(performance.now()-this.replay.started)/1100;
      const cycle=Math.floor(progress/this.trace.windows.length);
      // Restart the explanatory trace using the same completed edit's frames.
      if(cycle!==this.replay.cycle){this.offset=0;this.camera=0;this.replay.cycle=cycle;}
      this.replay.index=Math.floor(progress)%this.trace.windows.length;
      this.replay.phase=progress-Math.floor(progress);this.index=this.replay.index;
      this.slider.value=String(this.index);
    }
    const trace=this.trace;
    const total=trace?.frame_count||this.preview?.frames||this.example?.frames||40;
    const sequence=trace?.sequence||Array.from({length:total},(_,i)=>i);
    const w=trace?.window||this.request?.window||Number(document.getElementById('window').value)||7;
    const stride=trace?.stride||this.request?.stride||Number(document.getElementById('stride').value)||5;
    const step=trace?.windows[this.index];
    const targetOffset=step?.offset||0;
    const visible=Math.min(sequence.length,Math.max(12,w+7));
    const cameraTarget=Math.max(0,Math.min(sequence.length-visible,targetOffset-(visible-w-1)));
    this.offset+=(targetOffset-this.offset)*.3;this.camera+=(cameraTarget-this.camera)*.3;
    const moving=Math.abs(this.offset-targetOffset)>.01||Math.abs(this.camera-cameraTarget)>.01;
    if(!moving){this.offset=targetOffset;this.camera=cameraTarget;}
    const left=126,area=820,cell=area/visible,size=Math.min(54,cell-5);
    const rows=[26,112,208];
    const retained=new Set(step?.keep_frames||[]),inputs=new Set(step?.input_frames||[]);
    let completed=new Set(this.bank?.frames.keys()||[]);
    let generating=this.stage==='editing';
    if(this.replay){
      completed=new Set();generating=this.replay.phase<.62;
      for(const win of trace.windows){
        if(win.index<this.index || (win.index===this.index && !generating))win.keep_frames.forEach(f=>completed.add(f));
      }
    }
    const mode=this.replay?(this.replay.paused?'Replay · paused':'Replay · looping, slowed for explanation'):this.stage==='done'?'Completed · real frames':this.stage==='ready'?'Actual source & cached noise':this.stage==='motion'?'Preparing source motion':'Live · actual GPU windows';
    document.getElementById('trace-mode').textContent=mode;
    document.getElementById('pipeline').dataset.stage=this.stage;
    const stepText=step?`Window ${this.index+1} / ${trace.windows.length} · ${w} noise frames → ${step.keep_frames.length} output frames · stride ${stride}`:'Start editing to watch the window move';
    document.getElementById('trace-detail').textContent=stepText;
    const note=this.stage==='preparing'?'Running the inversion encoder on this source…'
      :this.stage==='motion'?'Preparing source motion for gentle temporal stabilization…'
      :this.replay?'Replay of this edit’s tensors and frame groups. Generation timings above are unchanged.'
      :this.result?.cache_hit===false?'Noise computed in this run. Green = frames kept; muted edges = context.'
      :'Cached inversion reused. Green = frames kept; muted edges = context.';
    const stabilized=this.result?.temporal_stabilization ?? this.request?.temporalStabilization ?? false;
    document.getElementById('pipeline-note').textContent=note+(stabilized && trace?' Output includes gentle temporal stabilization.':'');
    label('Video frames',10,48,'#253f33',12,true);
    label('Inversion encoder ↓',10,93,'#637267',10);
    label('Noise frames',10,134,'#253f33',12,true);
    label('T2I + your text ↓',10,185,'#637267',10);
    label(stabilized?'Stabilized frames':'Edited frames',10,231,'#253f33',12,true);
    label('Video timeline',10,286,'#637267',10);
    c.save();c.beginPath();c.rect(left-2,0,area+4,270);c.clip();
    const keptStart=targetOffset+(trace?.pad||0),keptEnd=keptStart+(step?.keep_positions.length||0);
    for(let position=Math.max(0,Math.floor(this.camera)-1);position<Math.min(sequence.length,Math.ceil(this.camera)+visible+1);position++){
      const frame=sequence[position],x=left+(position-this.camera)*cell+(cell-size)/2;
      const isContext=step && position>=targetOffset && position<targetOffset+w && !(position>=keptStart && position<keptEnd);
      label(String(frame+1).padStart(2,'0'),x,19,'#66776c',10);
      for(const y of rows){c.fillStyle='#edf0e9';c.fillRect(x,y,size,size);}
      this.atlas('source',frame,x,rows[0],size);
      this.atlas('noise',frame,x,rows[1],size);
      if(!this.assets && this.stage==='preparing')label('…',x+size/2-3,rows[1]+size/2,'#819184');
      arrow(x+size/2,rows[0]+size+4,rows[1]-7,this.assets?'#a6b7a6':'#dce1d8');
      const edited=this.bank?.frames.get(frame);
      if(edited && completed.has(frame)){
        c.drawImage(edited.bitmap,edited.x,edited.y,edited.width,edited.height,x,rows[2],size,size);
        c.strokeStyle='#4c8b66';c.lineWidth=1;c.strokeRect(x,rows[2],size,size);
      }
      if(isContext){c.fillStyle='rgba(247,248,241,.55)';c.fillRect(x,rows[1],size,size);}
      if(step && position>=keptStart && position<keptEnd){
        arrow(x+size/2,194,rows[2]-4,'#478960');
      }
    }
    if(step){
      const x=left+(this.offset-this.camera)*cell;
      c.strokeStyle='#668297';c.lineWidth=2;c.strokeRect(x,rows[1]-5,w*cell,size+10);
      c.fillStyle='rgba(68,134,88,.09)';
      c.fillRect(x+trace.pad*cell,rows[1]-5,step.keep_positions.length*cell,size+10);
      c.strokeStyle='#3d8557';c.strokeRect(x+trace.pad*cell,rows[1]-5,step.keep_positions.length*cell,size+10);
      label(`window ${w}`,x+4,rows[1]-10,'#58788c',10,true);
      const modelX=Math.max(left+2,Math.min(left+area-260,x+trace.pad*cell));
      c.fillStyle=generating?'#2e6749':'#e8eee4';c.fillRect(modelX,174,260,22);
      const target=this.request?.target||this.bank?.target||'';
      const title=`T2I  ·  ${target}`;
      label(title.length>38?title.slice(0,37)+'…':title,modelX+8,189,generating?'#fff':'#3c5444',10,true);
    }
    c.restore();
    const timelineCell=area/total;
    for(let frame=0;frame<total;frame++){
      c.fillStyle=completed.has(frame)?'#7daa86':'#e6ebe1';
      if(inputs.has(frame))c.fillStyle=retained.has(frame)?'#397a53':'#8fa8b8';
      c.fillRect(left+frame*timelineCell,276,timelineCell-2,12);
    }
    this.lastSnapshot={stage:this.stage,mode,index:this.index,window:w,stride,preview_id:this.preview?.id,
      assets_loaded:Boolean(this.assets),input_frames:step?.input_frames||[],keep_frames:step?.keep_frames||[],
      visible_output_frames:[...completed],seen_windows:[...this.seenWindows]};
    if(moving || (this.replay&&!this.replay.paused))this.schedule();
  }
}
window.StageTraceView=StageTraceView;

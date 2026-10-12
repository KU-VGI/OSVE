"""Single-station OSVE demo. Every requested edit runs on the GPU."""
from __future__ import annotations

import argparse
import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading
import time
import uuid

import imageio.v2 as imageio
from PIL import Image
import torch
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from osve import config as C
from osve.models import load_osve
from osve.ufe import invert_frames, run_edit
from osve.video_io import video_to_tensor
from osve.stage_trace import make_preview, make_window_trace
from osve.temporal import ALGORITHM_VERSION, prepare_motion, TemporalStabilizer

ROOT=Path(__file__).resolve().parent
ASSETS=ROOT/'examples/stage'
OUTPUT=ROOT/'outputs/stage_demo/live'
OUTPUT.mkdir(exist_ok=True,parents=True)
ASSETS.mkdir(exist_ok=True,parents=True)
NOISE_CACHE=ROOT/'outputs/stage_demo/inversion_cache'
NOISE_CACHE.mkdir(exist_ok=True,parents=True)
TRACE_ASSETS=ROOT/'outputs/stage_demo/inversion_previews'
TRACE_ASSETS.mkdir(exist_ok=True,parents=True)
MOTION_CACHE=ROOT/'outputs/stage_demo/motion_cache'
MOTION_CACHE.mkdir(exist_ok=True,parents=True)
MOTION_IMPLEMENTATION=hashlib.sha256(b''.join(
    (ROOT/'osve'/name).read_bytes() for name in ('temporal.py','video_io.py'))).hexdigest()
app=FastAPI(title='OSVE interactive demo')
app.mount('/assets',StaticFiles(directory=str(ASSETS)),name='assets')
app.mount('/results',StaticFiles(directory=str(OUTPUT)),name='results')
app.mount('/inversion-previews',StaticFiles(directory=str(TRACE_ASSETS)),name='inversion-previews')
pool=ThreadPoolExecutor(max_workers=1)
lock=threading.RLock()
jobs={}
inputs={}
cache=OrderedDict()
motion_cache=OrderedDict()
catalog=[]
models=None
settings={'window':7,'stride':5,'decode_batch':8,'encoder':str(C.DEFAULT_ENCODER_CKPT)}
inversion_signature=''


class EditRequest(BaseModel):
    input_id: str = Field(min_length=1,max_length=64)
    target_prompt: str = Field(min_length=1,max_length=240)
    source_prompt: str | None = Field(default=None,max_length=240)
    window: int = Field(default=7,ge=3,le=31)
    stride: int | None = Field(default=None,ge=1,le=29)
    reuse_source: bool = True
    progressive: bool = False
    start_frame: int = Field(default=0,ge=0,le=39)
    guidance: float = Field(default=1.0,ge=1.0,le=3.0)
    decode_kept_frames_only: bool = True
    temporal_stabilization: bool = True


class ClientTiming(BaseModel):
    click_to_preview_seconds: float = Field(ge=0,le=3600)
    first_preview_seconds: float | None = Field(default=None,ge=0,le=3600)
    playback_started: bool


class LiveTiming(BaseModel):
    first_change_seconds: float | None = Field(default=None,ge=0,le=3600)
    all_frames_seconds: float | None = Field(default=None,ge=0,le=3600)
    first_chunk_seconds: float | None = Field(default=None,ge=0,le=3600)
    superseded: bool = False
    painted_frames: int = Field(default=0,ge=0)


class EditCancelled(Exception):
    pass


def check_cancelled(job_id):
    with lock:
        if jobs[job_id].get('cancel_requested'):
            raise EditCancelled()


def export_chunk(folder,index,frames,indices):
    arrays=pixels(frames)
    height,width=arrays.shape[1:3]
    columns=min(7,len(arrays))
    atlas=Image.new('RGB',(columns*width,((len(arrays)+columns-1)//columns)*height))
    for j,array in enumerate(arrays):
        atlas.paste(Image.fromarray(array),((j%columns)*width,(j//columns)*height))
    path=folder/f'chunk_{index}.jpg'
    atlas.save(path,quality=92)
    return {'index':index,'url':f'/results/{folder.name}/{path.name}',
            'frames':indices,'columns':columns,'width':width,'height':height}


def dump(path,data):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n')
    temporary.replace(path)


def pixels(tensor):
    return ((tensor.detach().cpu().float().clamp(-1,1)+1)*127.5).byte().permute(0,2,3,1).numpy()


def export(tensor,path,fps):
    imageio.mimwrite(path,pixels(tensor),fps=fps,codec='libx264',quality=None,macro_block_size=1,
        ffmpeg_params=['-crf','18','-preset','veryfast','-movflags','+faststart'])


def update(job_id,**values):
    with lock: jobs[job_id].update(values)


def source_key(item,prompt): return (item['sha256'],prompt,40,inversion_signature)


def noise_cache_path(key):
    digest=hashlib.sha256(json.dumps(key).encode()).hexdigest()
    return NOISE_CACHE/f'{digest}.pt'


def motion_key(item):
    # Source motion is independent of the inversion encoder and editing prompt.
    return (item['sha256'],40,512,ALGORITHM_VERSION,MOTION_IMPLEMENTATION)


def prepare_source_motion(item,frames,reuse=True):
    key=motion_key(item)
    with lock:
        if reuse and key in motion_cache:
            motion_cache.move_to_end(key)
            return motion_cache[key],True,0.
    started=time.perf_counter()
    path=MOTION_CACHE/(hashlib.sha256(json.dumps(key).encode()).hexdigest()+'.pt')
    motion=None;disk_hit=False
    if reuse and path.exists():
        try:
            saved=torch.load(path,map_location='cpu',weights_only=True)
            candidate=saved['motion'];n,_,h,w=frames.shape
            if (saved['key']==list(key) and candidate['version']==ALGORITHM_VERSION
                and tuple(candidate['shape'])==tuple(frames.shape)
                and candidate['grid'].shape==(n-1,h,w,2)
                and candidate['confidence'].shape==(n-1,h,w)
                and torch.isfinite(candidate['grid']).all()
                and torch.isfinite(candidate['confidence']).all()
                and candidate['confidence'].min()>=0 and candidate['confidence'].max()<=1):
                motion=candidate;disk_hit=True
        except Exception as exc:
            print(f'Rebuilding unreadable motion cache: {exc}',flush=True)
    if motion is None:
        motion=prepare_motion(frames)
        temporary=path.with_suffix('.tmp')
        torch.save({'key':list(key),'motion':motion},temporary)
        temporary.replace(path)
    with lock:
        motion_cache[key]=motion;motion_cache.move_to_end(key)
        while len(motion_cache)>8:motion_cache.popitem(last=False)
    return motion,disk_hit,time.perf_counter()-started


@torch.inference_mode()
def prepare(item,prompt,reuse=True,on_inversion=None):
    key=source_key(item,prompt)
    with lock:
        if reuse and key in cache:
            cache.move_to_end(key)
            return cache[key],True,0.
    started=time.perf_counter()
    x,fps=video_to_tensor(str(item['path']),max_frames=40)
    saved_path=noise_cache_path(key);z=None;disk_hit=False
    if reuse and saved_path.exists():
        try:
            saved=torch.load(saved_path,map_location='cpu',weights_only=True)
            candidate=saved['noise']
            if saved['key']==list(key) and candidate.shape==(len(x),4,64,64) and torch.isfinite(candidate).all():
                z=candidate;disk_hit=True
        except Exception as exc:
            print(f'Rebuilding unreadable inversion cache: {exc}',flush=True)
    if z is None:
        if on_inversion is not None:on_inversion()
        torch.manual_seed(42)
        z=invert_frames(models,x,prompt,batch_size=8,verbose=False)
        torch.cuda.synchronize()
        temporary=saved_path.with_suffix('.tmp')
        torch.save({'key':list(key),'noise':z},temporary)
        temporary.replace(saved_path)
    if item.get('prepared_asset'):
        url=item['url']
    else:
        source_path=item['path'].with_name('prepared.mp4')
        export(x,source_path,fps)
        url=f"/results/{source_path.parent.name}/{source_path.name}"
    preview=make_preview(TRACE_ASSETS,key,x,z)
    value={'frames':x,'fps':fps,'noise':z,'source_url':url,'preview':preview}
    with lock:
        cache[key]=value;cache.move_to_end(key)
        while len(cache)>8:cache.popitem(last=False)
    return value,disk_hit,time.perf_counter()-started


@torch.inference_mode()
def generate(job_id,request):
    folder=OUTPUT/job_id;folder.mkdir()
    started=time.perf_counter()
    try:
        check_cancelled(job_id)
        item=inputs[request.input_id]
        prompt=(request.source_prompt or item['source_prompt']).strip()
        update(job_id,state='running',stage='Checking source cache')
        prepared,hit,preparation_seconds=prepare(item,prompt,request.reuse_source,
            on_inversion=lambda:update(job_id,stage='Preparing source'))
        check_cancelled(job_id)
        x,fps=prepared['frames'],prepared['fps']
        motion=None;motion_hit=None;motion_seconds=0.
        if request.temporal_stabilization:
            update(job_id,stage='Preparing motion',temporal_stabilization=True)
            motion,motion_hit,motion_seconds=prepare_source_motion(item,x,request.reuse_source)
            check_cancelled(job_id)
        start_frame=request.start_frame%len(x) if request.progressive else 0
        noise=prepared['noise'].roll(-start_frame,dims=0) if start_frame else prepared['noise']
        chunks=[];window_events=[];stabilized_frames=[]
        trace=make_window_trace(len(x),request.window,request.stride,start_frame)
        update(job_id,stage='Editing',cache_hit=hit,frames_total=len(x),frames_done=0,
               source_url=prepared['source_url'],fps=fps,start_frame=start_frame,chunks=[],
               preview=prepared['preview'],trace=trace,window_events=[],
               temporal_stabilization=request.temporal_stabilization)
        editing_start=time.perf_counter();first_preview=None
        stabilizer=TemporalStabilizer(motion,device=models.device,alpha=.3) if motion is not None else None
        if stabilizer is not None:torch.cuda.synchronize()
        stabilization_seconds=time.perf_counter()-editing_start if stabilizer is not None else 0.
        def on_window_start(offset):
            check_cancelled(job_id)
            event={'index':offset//request.stride,'started_seconds':time.perf_counter()-started}
            window_events.append(event)
            update(job_id,active_window=event['index'],window_events=list(window_events))
        def on_window(offset,frames):
            nonlocal first_preview,stabilization_seconds
            check_cancelled(job_id)
            indices=[(start_frame+offset+j)%len(x) for j in range(len(frames))]
            if stabilizer is not None:
                filter_start=time.perf_counter()
                frames=stabilizer.process(frames.clamp(-1,1),indices)
                stabilization_seconds+=time.perf_counter()-filter_start
                stabilized_frames.append(frames)
            if request.progressive:
                chunk=export_chunk(folder,len(chunks),frames,indices)
                chunk['ready_seconds']=time.perf_counter()-started
                chunks.append(chunk)
                update(job_id,chunks=list(chunks))
            if first_preview is None:
                # Show a real decoded frame immediately; never a saved edit.
                Image.fromarray(pixels(frames[:1])[0]).save(folder/'preview.jpg',quality=92)
                first_preview=time.perf_counter()-started
                update(job_id,preview_url=f'/results/{job_id}/preview.jpg',
                       first_preview_backend_seconds=first_preview)
            update(job_id,frames_done=offset+len(frames))
        result=run_edit(models,x,prompt,request.target_prompt.strip(),
            mode='sliding',grid_rows=1,grid_cols=request.window,stride=request.stride,
            edit_guidance_scale=request.guidance,
            z_T_hats=noise,verbose=False,fast_decode=False,
            on_window=on_window,decode_frame_batch_size=settings['decode_batch'],
            decode_kept_frames_only=request.decode_kept_frames_only,on_window_start=on_window_start)
        torch.cuda.synchronize();editing_seconds=time.perf_counter()-editing_start
        check_cancelled(job_id)
        if stabilizer is not None:
            # Stream, replay thumbnails and downloaded MP4 use the same frames.
            result['edited']=torch.cat(stabilized_frames,dim=0)
        if not torch.isfinite(result['edited']).all(): raise RuntimeError('Non-finite output')
        if start_frame:result['edited']=result['edited'].roll(start_frame,dims=0)
        update(job_id,stage='Making video playable')
        export_start=time.perf_counter();export(result['edited'],folder/'edited.mp4',fps)
        check_cancelled(job_id)
        report={'id':job_id,'state':'done','stage':'Complete','input_id':request.input_id,
            'input_sha256':item['sha256'],'source_prompt':prompt,'target_prompt':request.target_prompt.strip(),
            'cache_hit':hit,'output_cached':False,'source_preparation_seconds':preparation_seconds+motion_seconds,
            'motion_cache_hit':motion_hit,'motion_preparation_seconds':motion_seconds,
            'temporal_stabilization':request.temporal_stabilization,
            'stabilization_alpha':.3 if request.temporal_stabilization else 0.,
            'stabilization_seconds':stabilization_seconds,
            'stabilization_version':ALGORITHM_VERSION if request.temporal_stabilization else None,
            'editing_seconds':editing_seconds,'export_seconds':time.perf_counter()-export_start,
            'backend_seconds':time.perf_counter()-started,'first_preview_backend_seconds':first_preview,
            'frames_total':len(x),'frames_done':len(x),'fps':fps,'clip_seconds':len(x)/fps,
            'window':request.window,'stride':request.stride,'decode_frame_batch_size':settings['decode_batch'],
            'decode_kept_frames_only':request.decode_kept_frames_only,
            'generated_fps':len(x)/editing_seconds,
            'progressive':request.progressive,'start_frame':start_frame,'chunks':chunks,
            'preview':prepared['preview'],'trace':trace,'window_events':window_events,
            'active_window':len(trace['windows'])-1,
            'guidance':request.guidance,
            'model_dtype':'float16','vae_dtype':'float32','seed':42,'encoder':settings['encoder'],
            'gpu':torch.cuda.get_device_name(models.device),'completed_at_unix':time.time(),
            'source_url':prepared['source_url'],'preview_url':f'/results/{job_id}/preview.jpg',
            'output_url':f'/results/{job_id}/edited.mp4',
            'timing_scope':'Backend includes source preparation when uncached, GPU editing, temporal stabilization when enabled, preview export and final MP4 export. Browser measures click to playable video separately.'}
        dump(folder/'run.json',report)
        with lock:jobs[job_id]=report
        print(json.dumps(report),flush=True)
    except EditCancelled:
        update(job_id,state='cancelled',stage='Replaced by a newer prompt',cancelled_seconds=time.perf_counter()-started)
        dump(folder/'cancelled.json',dict(jobs[job_id]))
    except Exception as exc:
        if isinstance(exc,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache()
        update(job_id,state='failed',stage='Edit failed',error='The edit could not finish. Please try again.',detail=str(exc))
        dump(folder/'error.json',dict(jobs[job_id]));print(f'Edit {job_id} failed: {exc}',flush=True)


@app.get('/',response_class=HTMLResponse)
def index(): return (ROOT/'osve/stage_demo.html').read_text()


@app.get('/batch',response_class=HTMLResponse)
def batch_index(): return (ROOT/'osve/stage_batch.html').read_text()


@app.get('/stage-live.js')
def live_script(): return FileResponse(ROOT/'osve/stage_live.js',media_type='text/javascript')


@app.get('/stage-trace.js')
def trace_script(): return FileResponse(ROOT/'osve/stage_trace.js',media_type='text/javascript')


@app.get('/api/config')
def config():
    # Preset edits take effect on refresh without reloading the GPU models.
    menu=json.loads((ASSETS/'catalog.json').read_text())
    with lock:
        examples=[dict(example,url=inputs[example['id']]['url'],poster_url='/assets/'+example['poster'],
                       prepared=source_key(inputs[example['id']],example['source_prompt']) in cache,
                       motion_prepared=motion_key(inputs[example['id']]) in motion_cache,
                       preview=cache.get(source_key(inputs[example['id']],example['source_prompt']),{}).get('preview'))
                  for example in menu if example['id'] in inputs]
    return {'ready':models is not None,'examples':examples,'window':settings['window'],
        'stride':settings['stride'],'window_choices':list(range(3,32,2)),
        'default_id':'watchtower' if 'watchtower' in inputs else catalog[0]['id'],
        'output_cached':False,'inversion_cache_persistent':True,
        'encoder_checkpoint':settings['encoder'],'temporal_stabilization':True,
        'stabilization_alpha':.3,'motion_cache_persistent':True}


@app.post('/api/upload')
async def upload(video:UploadFile=File(...)):
    # Local single-station use, bounded to the same 40-frame editing workload.
    data=await video.read(64*1024*1024+1);await video.close()
    if not data: raise HTTPException(400,'Choose a video file.')
    if len(data)>64*1024*1024:raise HTTPException(413,'Choose a video smaller than 64 MB.')
    input_id=uuid.uuid4().hex;folder=OUTPUT/input_id;folder.mkdir()
    path=folder/'upload.mp4';path.write_bytes(data)
    try:
        x,fps=await asyncio.to_thread(video_to_tensor,str(path),40)
        if len(x)<8:raise ValueError('The clip needs at least 8 frames.')
        await asyncio.to_thread(export,x,folder/'prepared.mp4',fps)
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(400,'This file could not be read as a video with at least 8 frames.') from exc
    item={'path':folder/'prepared.mp4','sha256':hashlib.sha256(data).hexdigest(),
          'source_prompt':'','url':f'/results/{input_id}/prepared.mp4','prepared_asset':True}
    with lock:inputs[input_id]=item
    return {'id':input_id,'url':item['url'],'frames':len(x),'fps':fps}


@app.post('/api/edit')
def edit(request:EditRequest):
    if models is None:raise HTTPException(503,'The model is still loading.')
    if request.input_id not in inputs:raise HTTPException(400,'Choose a source clip.')
    if request.window%2!=1:raise HTTPException(400,'Choose an odd window size.')
    if request.stride is None:request.stride=request.window-2
    if request.stride>=request.window or (request.window-request.stride)%2:
        raise HTTPException(400,'Stride must be odd and smaller than the window.')
    prompt=(request.source_prompt or inputs[request.input_id]['source_prompt']).strip()
    if not prompt or not request.target_prompt.strip():raise HTTPException(400,'Describe the source and the edit.')
    with lock:
        if any(j['state'] in ('queued','running') for j in jobs.values()):
            raise HTTPException(409,'Another edit is running. Please wait a moment.')
        job_id=uuid.uuid4().hex
        jobs[job_id]={'id':job_id,'state':'queued','stage':'Starting','frames_done':0,'frames_total':40}
    pool.submit(generate,job_id,request)
    return {'id':job_id}


@app.get('/api/jobs/{job_id}')
def job(job_id:str):
    with lock:
        if job_id not in jobs:raise HTTPException(404,'Unknown edit.')
        return dict(jobs[job_id])


@app.post('/api/jobs/{job_id}/cancel')
def cancel_job(job_id:str):
    with lock:
        if job_id not in jobs:raise HTTPException(404,'Unknown edit.')
        if jobs[job_id]['state'] in ('queued','running'):
            jobs[job_id]['cancel_requested']=True
        return {'state':jobs[job_id]['state']}


@app.post('/api/jobs/{job_id}/live-timing')
def live_timing(job_id:str,report:LiveTiming):
    with lock:
        if job_id not in jobs:raise HTTPException(404,'Unknown edit.')
    folder=OUTPUT/job_id
    if not folder.exists():raise HTTPException(409,'Edit is starting.')
    dump(folder/'live_timing.json',report.model_dump())
    return {'saved':True}


@app.post('/api/jobs/{job_id}/client-timing')
def client_timing(job_id:str,report:ClientTiming):
    with lock:
        if job_id not in jobs or jobs[job_id]['state']!='done':raise HTTPException(404,'No completed edit.')
    dump(OUTPUT/job_id/'client_timing.json',report.model_dump())
    return {'saved':True}


def main():
    global models,catalog,inversion_signature
    parser=argparse.ArgumentParser()
    parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,default=7874)
    parser.add_argument('--device',default='cuda:0');parser.add_argument('--window',type=int,default=7,choices=range(3,32,2))
    parser.add_argument('--stride',type=int,default=None)
    parser.add_argument('--encoder-ckpt',default=str(C.DEFAULT_ENCODER_CKPT))
    parser.add_argument('--no-prepare',action='store_true')
    args=parser.parse_args();torch.set_num_threads(8)
    import cv2
    cv2.setNumThreads(1)
    if args.stride is None:args.stride=args.window-2
    if args.stride<1 or args.stride>=args.window or (args.window-args.stride)%2:
        parser.error('--stride must be positive, odd, and smaller than --window')
    args.encoder_ckpt=C.resolve_encoder_ckpt(args.encoder_ckpt)
    settings.update(window=args.window,stride=args.stride,encoder=args.encoder_ckpt)
    encoder=Path(args.encoder_ckpt).resolve();stat=encoder.stat()
    # Changing the source, description, encoder, or inversion implementation
    # invalidates saved noise. Editing prompts and window settings do not.
    signature={'encoder':str(encoder),'size':stat.st_size,'modified_ns':stat.st_mtime_ns,
               'base_model':C.SD15_BASE,'model_dtype':'float16','vae_dtype':'float32',
               'seed':42,'timestep':999,'batch_size':8,'version':1}
    signature['implementation']=hashlib.sha256(b''.join(
        (ROOT/'osve'/name).read_bytes() for name in ('ufe.py','models.py','video_io.py','sampling.py'))).hexdigest()
    inversion_signature=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    entries=json.loads((ASSETS/'catalog.json').read_text())
    for entry in entries:
        path=ASSETS/entry['source'];input_id=entry['id']
        inputs[input_id]={'path':path,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                         'source_prompt':entry['source_prompt'],'url':'/assets/'+entry['source'],'prepared_asset':True}
        catalog.append(dict(entry,url='/assets/'+entry['source'],poster_url='/assets/'+entry['poster']))
    models=load_osve(device=args.device,dtype=torch.float16,encoder_ckpt=args.encoder_ckpt,make_fast_vae=False).eval_()
    if not args.no_prepare:
        for entry in catalog:
            prepared,hit,seconds=prepare(inputs[entry['id']],entry['source_prompt'])
            print(f"Prepared {entry['id']}: {seconds:.2f}s ({'saved noise' if hit else 'inverted now'})",flush=True)
            _,motion_hit,motion_seconds=prepare_source_motion(inputs[entry['id']],prepared['frames'])
            print(f"Prepared motion {entry['id']}: {motion_seconds:.2f}s ({'saved motion' if motion_hit else 'computed now'})",flush=True)
        first=catalog[0];prepared,_,_=prepare(inputs[first['id']],first['source_prompt'])
        # Warm kernels only. This output is discarded and never served.
        warmup=run_edit(models,prepared['frames'],first['source_prompt'],first['presets'][0]['prompt'],
                 grid_cols=args.window,stride=args.stride,z_T_hats=prepared['noise'],verbose=False,
                 decode_frame_batch_size=settings['decode_batch'],decode_kept_frames_only=True)
        motion,_,_=prepare_source_motion(inputs[first['id']],prepared['frames'])
        TemporalStabilizer(motion,device=models.device,alpha=.3).process(
            warmup['edited'][:args.stride].clamp(-1,1),list(range(min(args.stride,len(warmup['edited'])))))
        del warmup
    print(f'OSVE ready: http://{args.host}:{args.port}',flush=True)
    uvicorn.run(app,host=args.host,port=args.port,log_level='warning')


if __name__=='__main__':main()

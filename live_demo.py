"""A compact, real OSVE app with browser click-to-preview timing.

Run with the OSVE Python environment. This serves actual inference locally;
there is no result substitution or timing replay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from osve import config as C
from osve.models import load_osve
from osve.ufe import invert_frames, run_edit
from osve.video_io import tensor_to_video, video_to_tensor

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'outputs/live_recording'
OUTPUT.mkdir(parents=True, exist_ok=True)
app = FastAPI(title='OSVE live demo')
app.mount('/media', StaticFiles(directory=str(OUTPUT)), name='media')
pool = ThreadPoolExecutor(max_workers=1)
job_lock = threading.Lock()
jobs = {}
inputs = {}
cache = {'key': None, 'latents': None}
models = None
settings = {'window': 23, 'encoder': str(C.DEFAULT_ENCODER_CKPT), 'fast_decode': False}


class EditRequest(BaseModel):
    input_id: str
    source_prompt: str = Field(default='wolf', min_length=1, max_length=200)
    target_prompt: str = Field(min_length=1, max_length=200)
    window: int = Field(default=23, ge=3, le=63)
    max_frames: int = Field(default=40, ge=8, le=240)


def dump(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def status(job_id, stage, **extra):
    with job_lock:
        jobs[job_id].update(stage=stage, **extra)


@torch.inference_mode()
def generate(job_id, request):
    job_dir = OUTPUT / job_id
    job_dir.mkdir()
    started = time.perf_counter()
    try:
        item = inputs[request.input_id]
        status(job_id, 'Reading video', state='running')
        x, fps = video_to_tensor(str(item['path']), max_frames=request.max_frames)
        key = (item['sha256'], request.max_frames, request.source_prompt.strip())
        hit = cache['key'] == key
        inversion_seconds = 0.0
        if not hit:
            status(job_id, 'Analyzing source', cache_hit=False)
            torch.manual_seed(42)
            torch.cuda.synchronize()
            start = time.perf_counter()
            latents = invert_frames(models, x, request.source_prompt.strip(), batch_size=8, verbose=False)
            torch.cuda.synchronize()
            inversion_seconds = time.perf_counter() - start
            cache.update(key=key, latents=latents)
        status(job_id, 'Editing video', cache_hit=hit)
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = run_edit(models, x, request.source_prompt.strip(), request.target_prompt.strip(),
                          mode='sliding', grid_rows=1, grid_cols=request.window,
                          stride=request.window - 2, batch_size=8, fast_decode=settings['fast_decode'],
                          z_T_hats=cache['latents'], verbose=False)
        torch.cuda.synchronize()
        edit_seconds = time.perf_counter() - start
        status(job_id, 'Saving video')
        start = time.perf_counter()
        tensor_to_video(x, str(job_dir / 'source.mp4'), fps=fps)
        tensor_to_video(result['edited'], str(job_dir / 'edited.mp4'), fps=fps)
        export_seconds = time.perf_counter() - start
        report = {
            'id': job_id, 'state': 'done', 'stage': 'Ready',
            'input_sha256': item['sha256'], 'source_prompt': request.source_prompt,
            'target_prompt': request.target_prompt, 'window': request.window,
            'stride': request.window - 2, 'frames': len(x), 'fps': fps,
            'encoder': settings['encoder'], 'seed': 42, 'fast_decode': settings['fast_decode'],
            'use_anchor': False, 'cache_hit': hit,
            'inversion_seconds': inversion_seconds, 'editing_seconds': edit_seconds,
            'export_seconds': export_seconds, 'backend_seconds': time.perf_counter() - started,
            'completed_at_unix': time.time(), 'gpu': torch.cuda.get_device_name(models.device),
            'source_url': f'/media/{job_id}/source.mp4',
            'output_url': f'/media/{job_id}/edited.mp4',
            'timing_scope': 'Backend includes decode, inversion if uncached, editing, and MP4 exports. Browser click-to-playable is saved separately.',
        }
        dump(job_dir / 'run.json', report)
        with job_lock:
            jobs[job_id] = report
        print(json.dumps(report), flush=True)
    except Exception as exc:
        status(job_id, 'Failed', state='failed', error=str(exc))
        dump(job_dir / 'error.json', jobs[job_id])
        print(f'Job {job_id} failed: {exc}', flush=True)


@app.get('/', response_class=HTMLResponse)
def index():
    return (ROOT / 'osve/live_demo.html').read_text()


@app.get('/api/config')
def config():
    return {'ready': models is not None, 'window': settings['window'],
            'example_id': 'example', 'example_url': '/media/example/source.mp4'}


@app.post('/api/upload')
async def upload(video: UploadFile = File(...)):
    data = await video.read()
    if not data:
        raise HTTPException(400, 'Choose a video file.')
    input_id = uuid.uuid4().hex
    folder = OUTPUT / input_id
    folder.mkdir()
    path = folder / 'source.mp4'
    path.write_bytes(data)
    inputs[input_id] = {'path': path, 'sha256': hashlib.sha256(data).hexdigest()}
    return {'id': input_id, 'url': f'/media/{input_id}/source.mp4'}


@app.post('/api/edit')
def edit(request: EditRequest):
    if models is None:
        raise HTTPException(503, 'Model is loading.')
    if request.input_id not in inputs:
        raise HTTPException(400, 'Choose a video first.')
    if request.window % 2 != 1:
        raise HTTPException(400, 'Use an odd window size.')
    if not request.source_prompt.strip() or not request.target_prompt.strip():
        raise HTTPException(400, 'Enter both prompts.')
    with job_lock:
        if any(j['state'] in ('queued', 'running') for j in jobs.values()):
            raise HTTPException(409, 'An edit is already running.')
        job_id = uuid.uuid4().hex
        jobs[job_id] = {'id': job_id, 'state': 'queued', 'stage': 'Starting',
                        'request_received_at_unix': time.time()}
    pool.submit(generate, job_id, request)
    return {'id': job_id}


@app.get('/api/jobs/{job_id}')
def job(job_id: str):
    with job_lock:
        if job_id not in jobs:
            raise HTTPException(404, 'Unknown edit.')
        return dict(jobs[job_id])


@app.post('/api/jobs/{job_id}/client-timing')
def client_timing(job_id: str, report: dict):
    if job_id not in jobs or jobs[job_id]['state'] != 'done':
        raise HTTPException(404, 'No completed edit.')
    dump(OUTPUT / job_id / 'client_timing.json', report)
    return {'saved': True}


def main():
    global models
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=7874)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--window', type=int, default=23)
    parser.add_argument('--encoder-ckpt', default=str(C.DEFAULT_ENCODER_CKPT))
    parser.add_argument('--fast-decode', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(8)
    settings.update(window=args.window, encoder=args.encoder_ckpt, fast_decode=args.fast_decode)
    example = OUTPUT / 'example'
    example.mkdir(exist_ok=True)
    shutil.copyfile(C.EXAMPLE_VIDEO, example / 'source.mp4')
    inputs['example'] = {'path': example / 'source.mp4',
                         'sha256': hashlib.sha256(C.EXAMPLE_VIDEO.read_bytes()).hexdigest()}
    models = load_osve(device=args.device, dtype=torch.float16,
                       encoder_ckpt=args.encoder_ckpt, make_fast_vae=args.fast_decode).eval_()
    uvicorn.run(app, host=args.host, port=args.port, log_level='warning')


if __name__ == '__main__':
    main()

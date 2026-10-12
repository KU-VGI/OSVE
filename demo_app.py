#!/usr/bin/env python
"""Gradio demo for OSVE (DMD2 SD1.5): upload a video, type source/target prompts.

    python demo_app.py --device cuda:0 --port 7862

Inversion is cached per (video, source prompt, frame count), so trying several
target prompts on the same clip only pays the generation cost.

This demo drives the same `osve` package as edit_video.py, i.e. per-frame
inversion followed by sliding-window UFE. The earlier standalone demo (kept at
the original research demo) instead ran the encoder on already
tiled windows; outputs differ slightly.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from osve import config as C
from osve.models import load_osve
from osve.ufe import invert_frames, run_edit
from osve.video_io import tensor_to_video, video_to_tensor

MODELS = None
RUN_LOCK = threading.Lock()
INVERSION_CACHE = {"key": None, "z_T_hats": None}
OUTPUT_ROOT = C.OSVE_ROOT / "outputs" / "demo"


def _fingerprint(path: str):
    st = os.stat(path)
    return (os.path.abspath(path), st.st_size, int(st.st_mtime))


def process(video_path, source_prompt, target_prompt, max_frames, guidance,
            window, stride, batch_size, use_anchor, do_recon, progress=None):
    import gradio as gr

    if not video_path:
        raise gr.Error("비디오를 업로드해 주세요.")
    if not source_prompt.strip() or not target_prompt.strip():
        raise gr.Error("source / target 프롬프트를 입력해 주세요.")

    window, stride = int(window), int(stride)
    batch_size, max_frames = int(batch_size), int(max_frames)
    if window <= stride:
        raise gr.Error(f"window({window})는 stride({stride})보다 커야 합니다.")
    if (window - stride) % 2 != 0:
        raise gr.Error(f"(window - stride)는 짝수여야 합니다: {window}-{stride}={window-stride}")

    with RUN_LOCK:
        if progress:
            progress(0.0, desc="Decoding video")
        x_0, fps = video_to_tensor(video_path, max_frames=max_frames)
        out_fps = min(fps, 30.0)

        run_dir = OUTPUT_ROOT / time.strftime("%Y%m%d_%H%M%S")
        run_dir.mkdir(parents=True, exist_ok=True)
        src_path = tensor_to_video(x_0, str(run_dir / "source_cropped.mp4"), out_fps)

        key = (_fingerprint(video_path), max_frames, source_prompt.strip())
        cache_hit = INVERSION_CACHE["key"] == key
        if cache_hit:
            z_T_hats = INVERSION_CACHE["z_T_hats"]
            inv_time = 0.0
        else:
            if progress:
                progress(0.1, desc="One-step inversion (cached for later prompts)")
            t0 = time.time()
            z_T_hats = invert_frames(MODELS, x_0, source_prompt.strip(), batch_size)
            inv_time = time.time() - t0
            INVERSION_CACHE.update(key=key, z_T_hats=z_T_hats)

        if progress:
            progress(0.5, desc="Unified-Frame Editing")
        res = run_edit(
            MODELS, x_0, source_prompt.strip(), target_prompt.strip(),
            mode="sliding", grid_rows=1, grid_cols=window, stride=stride,
            use_anchor=bool(use_anchor), anchor_idx=0, batch_size=batch_size,
            edit_guidance_scale=float(guidance), do_reconstruction=bool(do_recon),
            z_T_hats=z_T_hats, verbose=False,
        )

        if progress:
            progress(0.95, desc="Saving videos")
        edit_path = tensor_to_video(res["edited"], str(run_dir / "edited.mp4"), out_fps)
        recon_path = (tensor_to_video(res["reconstruction"], str(run_dir / "reconstruction.mp4"),
                                      out_fps) if "reconstruction" in res else None)

    inv_str = "cache HIT (skipped)" if cache_hit else f"{inv_time:.2f}s (cached)"
    log = (f"frames: {x_0.shape[0]} @ {out_fps:.1f}fps | window={window}, stride={stride}, "
           f"anchor={'on' if use_anchor else 'off'}\n"
           f"inversion: {inv_str} | editing: {res['timings']['editing']:.2f}s\n"
           f"saved to {run_dir}")
    return src_path, edit_path, recon_path, log


def build_ui():
    import gradio as gr

    default_video = str(C.EXAMPLE_VIDEO) if C.EXAMPLE_VIDEO.exists() else None

    with gr.Blocks(title="OSVE — One Step Video Editing (DMD2)") as demo:
        gr.Markdown(
            "## OSVE — One Step Video Editing (DMD2 SD1.5)\n"
            "단일 forward pass inversion + Unified-Frame Editing. "
            "source(원본) / target(바꿀 내용) 프롬프트를 입력하세요. (512×512 center crop)"
        )
        with gr.Row():
            with gr.Column():
                video_in = gr.Video(label="입력 비디오", value=default_video)
                source_prompt = gr.Textbox(label="Source prompt", value="wolf")
                target_prompt = gr.Textbox(label="Target prompt", value="cheetah")
                max_frames = gr.Slider(8, 240, value=40, step=1, label="최대 프레임 수")
                guidance = gr.Slider(1.0, 5.0, value=1.0, step=0.1,
                                     label="Editing guidance scale (1.0 = CFG off)")
                do_recon = gr.Checkbox(label="Reconstruction 비디오도 생성", value=False)
                with gr.Accordion("고급 설정 (UFE tiling)", open=False):
                    gr.Markdown("window=7 / stride=5 / batch=8 이 40프레임 기준 가장 빠르고 "
                                "경계 flicker도 낮았던 세팅입니다. (window - stride)는 짝수여야 합니다.")
                    window = gr.Slider(3, 31, value=7, step=2, label="Window (grid cols)")
                    stride = gr.Slider(1, 29, value=5, step=2, label="Stride")
                    batch_size = gr.Slider(1, 16, value=8, step=1, label="Inversion batch size")
                    use_anchor = gr.Checkbox(label="Anchor frame 사용 (긴 영상 일관성)", value=False)
                run_btn = gr.Button("Run", variant="primary")
            with gr.Column():
                video_src = gr.Video(label="Source (cropped)")
                video_edit = gr.Video(label="Edited")
                video_recon = gr.Video(label="Reconstruction")
                log_box = gr.Textbox(label="Log", lines=4)

        if default_video:
            gr.Examples(
                examples=[[default_video, "wolf", t] for t in
                          ("cheetah", "jaguar", "leopard", "husky dog")],
                inputs=[video_in, source_prompt, target_prompt],
            )

        def _run(v, sp, tp, mf, gs, w, s, bs, ua, dr, progress=gr.Progress()):
            return process(v, sp, tp, mf, gs, w, s, bs, ua, dr, progress=progress)

        run_btn.click(_run,
                      inputs=[video_in, source_prompt, target_prompt, max_frames, guidance,
                              window, stride, batch_size, use_anchor, do_recon],
                      outputs=[video_src, video_edit, video_recon, log_box])
    return demo


def main() -> None:
    global MODELS
    p = argparse.ArgumentParser()
    p.add_argument("--device", default=None)
    p.add_argument("--encoder-ckpt", default=str(C.DEFAULT_ENCODER_CKPT))
    p.add_argument("--port", type=int, default=7862)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--share", action="store_true")
    args = p.parse_args()

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    MODELS = load_osve(device=device, dtype=dtype, encoder_ckpt=args.encoder_ckpt,
                       make_fast_vae=True)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    build_ui().queue(max_size=8).launch(
        server_name=args.host, server_port=args.port, share=args.share,
        allowed_paths=[str(C.OSVE_ROOT / "examples"), str(OUTPUT_ROOT)],
    )


if __name__ == "__main__":
    main()

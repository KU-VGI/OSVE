#!/usr/bin/env python
"""OSVE inference CLI: one-step inversion + Unified-Frame Editing.

Single video:

    python edit_video.py --video examples/wolf.mp4 \
        --source_prompt "wolf" --target_prompt "tiger" \
        --mode sliding --grid_cols 7 --stride 5 --max_frames 40 \
        --output_dir outputs/wolf_to_tiger

Batch (evaluation task JSON -- a list of
{"video_path", "souce_prompt": [...], "target_prompt": [...]}):

    python edit_video.py --tasks_json evaluate/eval_selected_90.json \
        --mode sliding --grid_cols 9 --stride 5 --max_frames 90 \
        --output_dir outputs/eval90

Modes:
    framewise  no tiling; each frame edited alone (ablation)
    fixed      UFE over disjoint groups of grid_rows*grid_cols frames
    sliding    UFE over overlapping windows (+ optional anchor); long videos

Inversion runs once per (video, source prompt) and is reused across every target
prompt of that entry, which is where the batch speedup comes from.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from osve import config as C
from osve.models import load_osve
from osve.ufe import invert_frames, run_edit
from osve.video_io import load_source, save_frames, tensor_to_video


def slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_")[:60] or "prompt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_argument_group("source")
    src.add_argument("--video", type=str, default=None,
                     help="mp4 file or directory of frames")
    src.add_argument("--source_prompt", type=str, default=None)
    src.add_argument("--target_prompt", type=str, nargs="+", default=None)
    src.add_argument("--tasks_json", type=str, default=None)
    src.add_argument("--max_frames", type=int, default=40)
    src.add_argument("--frame_stride", type=int, default=1)
    src.add_argument("--crop_size", type=int, default=512)
    src.add_argument("--fps", type=float, default=None, help="override output fps")

    m = p.add_argument_group("models")
    m.add_argument("--base_model", type=str, default=C.SD15_BASE)
    m.add_argument("--teacher_weights", type=str, default=None)
    m.add_argument("--encoder_ckpt", type=str, default=str(C.DEFAULT_ENCODER_CKPT))
    m.add_argument("--device", type=str, default="cuda:0")
    m.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")

    u = p.add_argument_group("UFE")
    u.add_argument("--mode", choices=["framewise", "fixed", "sliding"], default="sliding")
    u.add_argument("--grid_rows", type=int, default=1)
    u.add_argument("--grid_cols", type=int, default=7)
    u.add_argument("--stride", type=int, default=5, help="sliding mode only")
    u.add_argument("--padding_mode", choices=["reflect", "replicate"], default="reflect")
    u.add_argument("--use_anchor", action="store_true")
    u.add_argument("--anchor_idx", type=int, default=0)
    u.add_argument("--anchor_strategy", type=str, default="fixed",
                   choices=["fixed", "random", "first", "pixel-c", "pixel-m", "dino",
                            "clip", "hybrid"],
                   help="how to pick the anchor frame (osve/anchor.py)")
    u.add_argument("--batch_size", type=int, default=8, help="inversion / framewise batch")
    u.add_argument("--guidance_scale", type=float, default=1.0)
    u.add_argument("--encoder_timestep", type=int, default=C.ENCODER_TIMESTEP)

    o = p.add_argument_group("output")
    o.add_argument("--output_dir", type=str, default=None)
    o.add_argument("--save_reconstruction", action="store_true")
    o.add_argument("--save_source", action="store_true")
    o.add_argument("--save_frames", action="store_true",
                   help="also dump PNG frames (metric scripts consume these)")
    o.add_argument("--quiet", action="store_true")
    return p.parse_args()


def pick_anchor(strategy: str, x_0, source_prompt: str, device, default_idx: int) -> int:
    if strategy in ("fixed", "first"):
        return 0 if strategy == "first" else default_idx
    from osve import anchor as A
    if strategy == "random":
        import random
        return random.randrange(0, x_0.shape[0])
    if strategy == "pixel-c":
        return A.pick_representative_frame_pixel_centroid(x_0, device, downsample_to=512)["centroid_index"]
    if strategy == "pixel-m":
        return A.pick_representative_frame_pixel_medoid(x_0, device, downsample_to=512)["medoid_index"]
    if strategy == "dino":
        return A.pick_representative_frame_with_dino_medoid(x_0, device)["medoid_index"]
    if strategy == "clip":
        return A.pick_best_frame_with_clip(x_0, source_prompt, device)["best_index"]
    if strategy == "hybrid":
        return A.pick_frame_clip_dino_additive(x_0, source_prompt, device, top_k=1)["index"]
    raise ValueError(f"unknown anchor strategy {strategy}")


def build_tasks(args):
    """-> [(video_path, source_prompt, [target_prompts...])]"""
    if args.tasks_json:
        entries = json.loads(Path(args.tasks_json).read_text())
        tasks = []
        for entry in entries:
            path = entry.get("video_path") or entry.get("video")
            sources = entry.get("source_prompt") or entry.get("souce_prompt")  # sic
            targets = entry.get("target_prompt")
            sources = [sources] if isinstance(sources, str) else list(sources)
            targets = [targets] if isinstance(targets, str) else list(targets)
            if len(sources) == 1:
                sources = sources * len(targets)
            # group by source prompt so inversion is shared
            grouped: dict[str, list[str]] = {}
            for s, t in zip(sources, targets):
                grouped.setdefault(s, []).append(t)
            for s, ts in grouped.items():
                tasks.append((path, s, ts))
        return tasks

    if not (args.video and args.source_prompt and args.target_prompt):
        raise SystemExit("provide --tasks_json, or --video/--source_prompt/--target_prompt")
    return [(args.video, args.source_prompt, list(args.target_prompt))]


def main() -> None:
    args = parse_args()
    verbose = not args.quiet
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]

    out_root = Path(args.output_dir or (C.OUTPUT_ROOT / time.strftime("edit_%Y%m%d_%H%M%S")))
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))

    tasks = build_tasks(args)
    models = load_osve(device=args.device, dtype=dtype, base_model=args.base_model,
                       teacher_weights=args.teacher_weights, encoder_ckpt=args.encoder_ckpt,
                       verbose=verbose)

    summary = []
    for video_path, source_prompt, target_prompts in tasks:
        name = Path(str(video_path).rstrip("/")).stem or "video"
        if verbose:
            print(f"\n=== {name} | source: {source_prompt!r} "
                  f"| {len(target_prompts)} target(s) ===")

        x_0, fps = load_source(video_path, max_frames=args.max_frames,
                               crop_size=args.crop_size, stride=args.frame_stride)
        fps = args.fps or min(fps, 30.0)

        anchor_idx = args.anchor_idx
        if args.use_anchor:
            anchor_idx = pick_anchor(args.anchor_strategy, x_0, source_prompt,
                                     models.device, args.anchor_idx)
            if verbose:
                print(f"    anchor frame: {anchor_idx} (strategy {args.anchor_strategy})")

        # inversion depends only on the source prompt -> compute once, reuse
        t0 = time.time()
        z_T_hats = invert_frames(models, x_0, source_prompt, args.batch_size,
                                 args.encoder_timestep, verbose)
        inversion_time = time.time() - t0

        task_dir = out_root / name / slug(source_prompt)
        task_dir.mkdir(parents=True, exist_ok=True)
        if args.save_source:
            tensor_to_video(x_0, str(task_dir / "source.mp4"), fps)

        for ti, target_prompt in enumerate(target_prompts):
            res = run_edit(
                models, x_0, source_prompt, target_prompt,
                mode=args.mode, grid_rows=args.grid_rows, grid_cols=args.grid_cols,
                stride=args.stride, padding_mode=args.padding_mode,
                use_anchor=args.use_anchor, anchor_idx=anchor_idx,
                batch_size=args.batch_size, edit_guidance_scale=args.guidance_scale,
                do_reconstruction=args.save_reconstruction and ti == 0,
                encoder_timestep=args.encoder_timestep, z_T_hats=z_T_hats, verbose=verbose,
            )

            tag = slug(target_prompt)
            tensor_to_video(res["edited"], str(task_dir / f"edit_{tag}.mp4"), fps)
            if args.save_frames:
                save_frames(res["edited"], str(task_dir / f"edit_{tag}_frames"))
            if "reconstruction" in res:
                tensor_to_video(res["reconstruction"], str(task_dir / "reconstruction.mp4"), fps)
                if args.save_frames:
                    save_frames(res["reconstruction"], str(task_dir / "reconstruction_frames"))

            summary.append({
                "video": str(video_path), "source_prompt": source_prompt,
                "target_prompt": target_prompt, "frames": int(x_0.shape[0]),
                "mode": args.mode, "grid": [args.grid_rows, args.grid_cols],
                "stride": args.stride, "use_anchor": args.use_anchor,
                "anchor_idx": anchor_idx if args.use_anchor else None,
                "inversion_sec": round(inversion_time, 4) if ti == 0 else 0.0,
                "editing_sec": round(res["timings"]["editing"], 4),
                "output": str(task_dir / f"edit_{tag}.mp4"),
            })

    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    total = sum(s["inversion_sec"] + s["editing_sec"] for s in summary)
    print(f"\n[osve] {len(summary)} edit(s) in {total:.2f}s -> {out_root}")


if __name__ == "__main__":
    main()

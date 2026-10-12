#!/usr/bin/env python
"""Evaluate OSVE edits, and compare runs side by side.

Consumes the directories `edit_video.py` writes (it reads their `summary.json`
and `config.json`, so no paths need repeating):

    python evaluate.py --run_dir outputs/wolf_ufe

    # A/B two encoders, two UFE settings, ... — anything that produced a run dir
    python evaluate.py --run_dir outputs/enc_recon --run_dir outputs/enc_sae \
        --label recon-only --label recon+SAE

Writes `metrics.json` + `metrics.csv` into each run dir and prints a table.

Metrics (see osve/metrics.py for exact definitions):

    clip_text        edited frames vs target prompt          higher = followed the prompt
    clip_directional (edit-src) image vs (tgt-src) text      higher = changed the right thing
    clip_frame       consecutive edited frames               higher = temporally stable
    warp_ssim        source-flow warp of edit_t vs edit_t+1  higher = motion preserved
    structure_ssim   edit vs source                          higher = geometry preserved
    recon_*          reconstruction vs source                inversion fidelity alone

clip_text and structure_ssim trade off against each other — a model that ignores
the prompt wins structure, one that redraws the scene wins clip_text. Read them
together, and use warp_ssim_source as the per-clip ceiling for warp_ssim.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from osve.metrics import CLIPScorer, WarpMetric, aggregate, evaluate_clip
from osve.video_io import load_source, read_video_tensor

TABLE_KEYS = ["clip_text", "clip_directional", "clip_frame", "warp_ssim",
              "warp_ssim_source", "structure_ssim", "structure_psnr",
              "recon_ssim", "recon_psnr"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", action="append", required=True,
                   help="directory produced by edit_video.py (repeatable)")
    p.add_argument("--label", action="append", default=None,
                   help="display name per run_dir (repeatable, same order)")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--no_clip", action="store_true", help="skip CLIP metrics")
    p.add_argument("--no_warp", action="store_true", help="skip RAFT warp metrics")
    p.add_argument("--max_frames", type=int, default=None,
                   help="cap frames per clip (default: whatever the run produced)")
    p.add_argument("--out_name", type=str, default="metrics")
    return p.parse_args()


def eval_run(run_dir: Path, clip: Optional[CLIPScorer], warp: Optional[WarpMetric],
             max_frames: Optional[int]) -> List[Dict]:
    summary = json.loads((run_dir / "summary.json").read_text())
    config = json.loads((run_dir / "config.json").read_text())

    rows: List[Dict] = []
    source_cache: Dict[tuple, torch.Tensor] = {}

    for entry in summary:
        edit_path = Path(entry["output"])
        if not edit_path.is_absolute():
            edit_path = run_dir.parent.parent / edit_path
        if not edit_path.exists():
            print(f"  [skip] missing {edit_path}")
            continue

        edited = read_video_tensor(str(edit_path), max_frames)

        key = (entry["video"], entry["frames"])
        if key not in source_cache:
            src, _ = load_source(entry["video"], max_frames=entry["frames"],
                                 crop_size=config.get("crop_size", 512),
                                 stride=config.get("frame_stride", 1))
            source_cache[key] = src
        source = source_cache[key]
        if max_frames:
            source = source[:max_frames]

        recon_path = edit_path.parent / "reconstruction.mp4"
        recon = read_video_tensor(str(recon_path), max_frames) if recon_path.exists() else None

        m = evaluate_clip(source, edited, entry["source_prompt"], entry["target_prompt"],
                          reconstruction=recon, clip=clip, warp=warp)
        m.update(video=Path(entry["video"]).stem,
                 source_prompt=entry["source_prompt"],
                 target_prompt=entry["target_prompt"],
                 mode=entry.get("mode"), stride=entry.get("stride"),
                 use_anchor=entry.get("use_anchor"),
                 editing_sec=entry.get("editing_sec"),
                 inversion_sec=entry.get("inversion_sec"))
        rows.append(m)
        print(f"  {m['video']:>12} | {entry['target_prompt'][:28]:<28} | "
              + " ".join(f"{k.split('_')[-1]} {m[k]:.3f}" for k in
                         ("clip_text", "clip_frame", "warp_ssim", "structure_ssim")
                         if k in m))
    return rows


def write_outputs(run_dir: Path, rows: List[Dict], agg: Dict[str, float],
                  out_name: str) -> None:
    (run_dir / f"{out_name}.json").write_text(
        json.dumps({"per_clip": rows, "mean": agg}, indent=2))
    if rows:
        keys = list(rows[0].keys())
        with (run_dir / f"{out_name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


def print_table(labels: List[str], aggs: List[Dict[str, float]]) -> None:
    keys = [k for k in TABLE_KEYS if any(k in a for a in aggs)]
    width = max(len(l) for l in labels) + 2
    header = "metric".ljust(18) + "".join(l.rjust(width) for l in labels)
    print("\n" + header)
    print("-" * len(header))
    for k in keys:
        line = k.ljust(18)
        for a in aggs:
            line += (f"{a[k]:.4f}" if k in a else "-").rjust(width)
        print(line)
    print("-" * len(header))
    for k in ("inversion_sec", "editing_sec"):
        if any(k in a for a in aggs):
            print(k.ljust(18) + "".join(
                (f"{a[k]:.3f}" if k in a else "-").rjust(width) for a in aggs))


def main() -> None:
    args = parse_args()
    run_dirs = [Path(d) for d in args.run_dir]
    labels = args.label or [d.name for d in run_dirs]
    if len(labels) != len(run_dirs):
        raise SystemExit("--label must be given once per --run_dir")

    clip = None if args.no_clip else CLIPScorer(device=args.device)
    warp = None if args.no_warp else WarpMetric(device=args.device)

    aggs = []
    for run_dir, label in zip(run_dirs, labels):
        print(f"\n=== {label}  ({run_dir}) ===")
        rows = eval_run(run_dir, clip, warp, args.max_frames)
        agg = aggregate(rows)
        write_outputs(run_dir, rows, agg, args.out_name)
        aggs.append(agg)
        print(f"  -> {run_dir/args.out_name}.json  ({len(rows)} clip(s))")

    print_table(labels, aggs)


if __name__ == "__main__":
    main()

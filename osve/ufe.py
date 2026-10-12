"""OSVE inference: single-step inversion + Unified-Frame Editing.

Faithful port of `run_full_edit_process_configurable_grid`, which in the original
tree lived only inside `Video_Test_iclr.ipynb` / `Video_Test_ECCV.ipynb` (every
`inference_*.py` in that tree imported it from `video_utils.video_util`, where it
did not exist -- those CLIs raised ImportError). See docs/PROVENANCE.md.

Pipeline
--------
    z_0        = VAE(frame)                        per frame
    z_T_hat    = E_theta(z_0, t=999, c_src)        per frame, ONE forward pass
    canvas     = tile(z_T_hat window)              UFE
    x_0_hat    = VAE^-1(G(canvas, c_tgt))          ONE generator step
    frames     = untile(x_0_hat)

Three generation modes:
    framewise   - no tiling, each frame independently (ablation / baseline)
    fixed       - disjoint groups of rows*cols frames
    sliding     - overlapping windows + reflect padding, optional global anchor
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional

import torch
from tqdm.auto import tqdm

from .models import OSVEModels
from .sampling import encode_prompt, sample
from .tiling import (pad_sequence_1d, tile_latents_from_group,
                     tile_with_growing_grid, untile_image_to_group)


# ------------------------------------------------------------------ inversion
@torch.no_grad()
def invert_frames(
    m: OSVEModels,
    x_0: torch.Tensor,
    source_prompt: str,
    batch_size: int = 8,
    encoder_timestep: int = 999,
    verbose: bool = True,
) -> torch.Tensor:
    """Per-frame single-step inversion. Returns z_T_hat on CPU, (N, 4, 64, 64)."""
    if m.encoder is None:
        raise ValueError("models were loaded without an inversion encoder")

    num = x_0.shape[0]
    src_embed, _ = encode_prompt(
        tokenizer=m.tokenizer, text_encoder=m.text_encoder, prompt=source_prompt,
        do_classifier_free_guidance=False, device=m.device)

    out = []
    for j in tqdm(range(0, num, batch_size), desc="inversion", disable=not verbose):
        xb = x_0[j:j + batch_size].to(m.device)
        with torch.autocast("cuda", dtype=torch.float32):
            z0 = m.vae.encode(xb).latent_dist.sample() * m.vae.config.scaling_factor
        with torch.autocast("cuda", dtype=m.dtype, enabled=(m.dtype != torch.float32)):
            zt = m.encoder(z0.to(m.dtype), encoder_timestep,
                           encoder_hidden_states=src_embed.expand(xb.shape[0], -1, -1),
                           return_dict=False)[0]
        out.append(zt.float().cpu())
    return torch.cat(out, dim=0)


@torch.no_grad()
def encode_frames(m: OSVEModels, x_0: torch.Tensor, batch_size: int = 8) -> torch.Tensor:
    """VAE-encode frames to z_0 (CPU). Useful for reconstruction-error metrics."""
    out = []
    for j in range(0, x_0.shape[0], batch_size):
        xb = x_0[j:j + batch_size].to(m.device)
        with torch.autocast("cuda", dtype=torch.float32):
            z0 = m.vae.encode(xb).latent_dist.sample() * m.vae.config.scaling_factor
        out.append(z0.float().cpu())
    return torch.cat(out, dim=0)


# ----------------------------------------------------------------- generation
def _decode(m: OSVEModels, z_0_hat: torch.Tensor, fast: bool = False) -> torch.Tensor:
    if fast and m.vae_fast is not None:
        return m.vae_fast.decode(
            (z_0_hat / m.vae.config.scaling_factor).to(torch.bfloat16), return_dict=False
        )[0].float().cpu()
    with torch.autocast("cuda", dtype=torch.float32):
        return m.vae.decode(z_0_hat / m.vae.config.scaling_factor, return_dict=False)[0].cpu()


def _generate(m: OSVEModels, latents: torch.Tensor, prompt_embeds: torch.Tensor,
              guidance_scale: float) -> torch.Tensor:
    with torch.autocast("cuda", dtype=m.dtype, enabled=(m.dtype != torch.float32)):
        return sample(
            unet=m.teacher, tokenizer=m.tokenizer, text_encoder=m.text_encoder,
            scheduler=m.scheduler, vae=m.vae, latents=latents.to(m.device, dtype=m.dtype),
            prompt_embeds=prompt_embeds.expand(latents.shape[0], -1, -1),
            guidance_scale=guidance_scale, return_type="pt", prev=False,
        )


@torch.no_grad()
def generate_framewise(m: OSVEModels, z_T_hats: torch.Tensor, prompt_embeds: torch.Tensor,
                       guidance_scale: float = 1.0, batch_size: int = 8,
                       fast_decode: bool = False, verbose: bool = True) -> torch.Tensor:
    """No tiling: one generator call per frame. Temporally inconsistent by design."""
    outs = []
    for j in tqdm(range(0, z_T_hats.shape[0], batch_size), desc="framewise", disable=not verbose):
        z0 = _generate(m, z_T_hats[j:j + batch_size], prompt_embeds, guidance_scale)
        outs.append(_decode(m, z0, fast_decode))
    return torch.cat(outs, dim=0)


@torch.no_grad()
def generate_fixed_grid(m: OSVEModels, z_T_hats: torch.Tensor, prompt_embeds: torch.Tensor,
                        grid_rows: int, grid_cols: int, guidance_scale: float = 1.0,
                        batch_size: int = 1, fast_decode: bool = False,
                        verbose: bool = True) -> torch.Tensor:
    """UFE over disjoint groups of `grid_rows * grid_cols` frames."""
    num = z_T_hats.shape[0]
    window = grid_rows * grid_cols

    tiles = []
    for i in range(num // window):
        tiles.append(tile_latents_from_group(z_T_hats[i * window:(i + 1) * window],
                                             grid_rows, grid_cols))
    rest = num % window
    if rest:
        tail = z_T_hats[num - rest:]
        tail = torch.cat([tail, tail[-1:].repeat(window - rest, 1, 1, 1)], dim=0)
        tiles.append(tile_latents_from_group(tail, grid_rows, grid_cols))
    if not tiles:
        return torch.empty(0)

    frames: List[torch.Tensor] = []
    for k in tqdm(range(0, len(tiles), batch_size), desc="ufe-fixed", disable=not verbose):
        batch = torch.cat(tiles[k:k + batch_size], dim=0)
        z0 = _generate(m, batch, prompt_embeds, guidance_scale)
        x0 = _decode(m, z0, fast_decode)
        for i in range(x0.shape[0]):
            frames.append(untile_image_to_group(x0[i:i + 1], grid_rows, grid_cols))
    return torch.cat(frames, dim=0)[:num]


@torch.no_grad()
def generate_sliding_grid(m: OSVEModels, z_T_hats: torch.Tensor, prompt_embeds: torch.Tensor,
                          grid_rows: int, grid_cols: int, stride: int,
                          guidance_scale: float = 1.0, padding_mode: str = "reflect",
                          use_anchor: bool = False, anchor_idx: int = 0,
                          fast_decode: bool = False, verbose: bool = True,
                          on_window: Optional[Callable] = None,
                          decode_frame_batch_size: int = 0,
                          decode_kept_frames_only: bool = False,
                          on_window_start: Optional[Callable] = None) -> torch.Tensor:
    """UFE with overlapping windows -- the long-video path.

    Each window is padded symmetrically by (window - stride) / 2 frames so only
    the centre `stride` frames are kept; the padded margins give every kept frame
    bidirectional temporal context. With `use_anchor`, a single global anchor
    frame is prepended to every window (the grid grows by one column) so distant
    windows stay tied to the same appearance; it is dropped after untiling.
    """
    num = z_T_hats.shape[0]
    window = grid_rows * grid_cols
    if window <= stride:
        raise ValueError(f"window ({window}) must be greater than stride ({stride})")
    if (window - stride) % 2 != 0:
        raise ValueError("(window - stride) must be even for symmetric padding")

    pad_size = (window - stride) // 2
    padded = pad_sequence_1d(z_T_hats, pad_size, padding_mode)

    anchor = None
    if use_anchor:
        if not 0 <= anchor_idx < num:
            raise ValueError(f"anchor_idx {anchor_idx} out of range for {num} frames")
        anchor = z_T_hats[anchor_idx:anchor_idx + 1].clone().contiguous()

    num_windows = math.ceil(num / stride)
    frames: List[torch.Tensor] = []
    for i in tqdm(range(num_windows), desc="ufe-sliding", disable=not verbose):
        win = padded[i * stride:i * stride + window]
        if win.shape[0] < window:                       # tail
            win = torch.cat([win, win[-1:].repeat(window - win.shape[0], 1, 1, 1)], dim=0)

        if anchor is not None:
            tiled, used_rows, used_cols, pad_count = tile_with_growing_grid(
                torch.cat([anchor, win], dim=0), grid_rows, grid_cols)
        else:
            tiled = tile_latents_from_group(win, grid_rows, grid_cols)
            used_rows, used_cols, pad_count = grid_rows, grid_cols, 0

        if on_window_start is not None:
            on_window_start(i * stride)
        z0 = _generate(m, tiled, prompt_embeds, guidance_scale)
        if decode_frame_batch_size > 0:
            # Temporal context is shared by the generator. Decode each frame's
            # latent independently, avoiding VAE attention across a wide canvas.
            # This also removes VAE convolution across adjacent frame borders.
            frame_latents = untile_image_to_group(z0, used_rows, used_cols)
            if decode_kept_frames_only:
                # Independent frame decoding needs only the frames retained
                # by this window. Context still passes through the generator.
                first = (1 if anchor is not None else 0) + pad_size
                count = min(stride, num - i * stride)
                frame_latents = frame_latents[first:first + count]
            untiled = torch.cat([
                _decode(m, frame_latents[j:j + decode_frame_batch_size], fast_decode)
                for j in range(0, len(frame_latents), decode_frame_batch_size)
            ], dim=0)
        else:
            x0 = _decode(m, z0, fast_decode)
            untiled = untile_image_to_group(x0, used_rows, used_cols)

        if decode_kept_frames_only and decode_frame_batch_size > 0:
            keep = untiled
        else:
            if anchor is not None:
                untiled = untiled[1:]
                if pad_count > 0:
                    untiled = untiled[:-pad_count]
            keep = untiled[pad_size:pad_size + stride]
        if on_window is not None:
            on_window(i * stride, keep[:num - i * stride])
        frames.append(keep)

    return torch.cat(frames, dim=0)[:num]


# ---------------------------------------------------------------- orchestrator
@torch.no_grad()
def run_edit(
    m: OSVEModels,
    x_0: torch.Tensor,
    source_prompt: str,
    target_prompt: str,
    mode: str = "sliding",              # framewise | fixed | sliding
    grid_rows: int = 1,
    grid_cols: int = 7,
    stride: int = 5,
    padding_mode: str = "reflect",
    use_anchor: bool = False,
    anchor_idx: int = 0,
    batch_size: int = 8,
    edit_guidance_scale: float = 1.0,
    recon_guidance_scale: float = 0.0,
    do_reconstruction: bool = False,
    encoder_timestep: int = 999,
    fast_decode: bool = False,
    z_T_hats: Optional[torch.Tensor] = None,
    verbose: bool = True,
    on_window: Optional[Callable] = None,
    decode_frame_batch_size: int = 0,
    decode_kept_frames_only: bool = False,
    on_window_start: Optional[Callable] = None,
) -> Dict:
    """Invert once, then decode under the source prompt (recon) and target prompt (edit).

    Pass a cached `z_T_hats` to re-edit the same video with a new target prompt
    without paying for inversion again -- inversion depends only on the source.
    """
    m.eval_()
    timings: Dict[str, float] = {}

    if z_T_hats is None:
        torch.cuda.synchronize()
        t0 = time.time()
        z_T_hats = invert_frames(m, x_0, source_prompt, batch_size, encoder_timestep, verbose)
        torch.cuda.synchronize()
        timings["inversion"] = time.time() - t0
    else:
        timings["inversion"] = 0.0

    src_embed, _ = encode_prompt(tokenizer=m.tokenizer, text_encoder=m.text_encoder,
                                 prompt=source_prompt, do_classifier_free_guidance=False,
                                 device=m.device)
    tgt_embed, _ = encode_prompt(tokenizer=m.tokenizer, text_encoder=m.text_encoder,
                                 prompt=target_prompt, do_classifier_free_guidance=False,
                                 device=m.device)

    def _run(prompt_embeds, guidance):
        if mode == "framewise":
            return generate_framewise(m, z_T_hats, prompt_embeds, guidance,
                                      batch_size, fast_decode, verbose)
        if mode == "fixed":
            return generate_fixed_grid(m, z_T_hats, prompt_embeds, grid_rows, grid_cols,
                                       guidance, max(1, batch_size // (grid_rows * grid_cols) or 1),
                                       fast_decode, verbose)
        if mode == "sliding":
            return generate_sliding_grid(m, z_T_hats, prompt_embeds, grid_rows, grid_cols,
                                         stride, guidance, padding_mode, use_anchor,
                                         anchor_idx, fast_decode, verbose, on_window,
                                         decode_frame_batch_size, decode_kept_frames_only,
                                         on_window_start)
        raise ValueError(f"unknown mode {mode!r}; use framewise, fixed or sliding")

    results: Dict = {"z_T_hats": z_T_hats, "timings": timings}

    if do_reconstruction:
        torch.cuda.synchronize()
        t0 = time.time()
        results["reconstruction"] = _run(src_embed, recon_guidance_scale)
        torch.cuda.synchronize()
        timings["reconstruction"] = time.time() - t0

    torch.cuda.synchronize()
    t0 = time.time()
    results["edited"] = _run(tgt_embed, edit_guidance_scale)
    torch.cuda.synchronize()
    timings["editing"] = time.time() - t0

    timings["total"] = sum(v for k, v in timings.items() if k != "total")
    if verbose:
        print("[osve] timings:", {k: round(v, 3) for k, v in timings.items()})
    return results

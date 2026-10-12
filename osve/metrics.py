"""Evaluation metrics for text-guided video editing.

Self-contained: pure torch + torchvision (RAFT) + transformers (CLIP). The `osve`
env has no `lpips`, `torchmetrics`, `piq`, `scipy` or `skimage`, so SSIM is
implemented here rather than imported.

All public functions take frames as (N, 3, H, W) in **[-1, 1]** — the convention
`osve.video_io` produces — and convert internally.

What is measured

    edit fidelity      CLIP-T      frame vs target prompt, cosine similarity
                       CLIP-Dir    directional: (edit - src) image vs (tgt - src) text
    temporal           CLIP-Frame  cosine sim between consecutive edited frames
                       Warp-SSIM   RAFT flow from the SOURCE video warps edit_t onto
                                   edit_{t+1}; SSIM of the two
    structure          PSNR/SSIM   edit vs source (how much geometry survived)
    inversion          PSNR/SSIM   reconstruction vs source (encoder fidelity alone)

Warp-SSIM follows the original `video_utils/video_util.py:
calculate_temporal_consistency_ssim` exactly, including its
`sampling_grid = grid - flow` sign, so numbers stay comparable with earlier runs.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F


# ------------------------------------------------------------------ utilities
def to_unit(frames: torch.Tensor) -> torch.Tensor:
    """[-1, 1] -> [0, 1], clamped."""
    return ((frames + 1) / 2).clamp(0, 1)


def _gaussian_window(window_size: int, sigma: float, channels: int,
                     device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = g[:, None] @ g[None, :]
    return window_2d.expand(channels, 1, window_size, window_size).contiguous()


def ssim(x: torch.Tensor, y: torch.Tensor, data_range: float = 1.0,
         window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Mean SSIM over a batch. Inputs (B, C, H, W) in [0, data_range].

    Gaussian-window SSIM with the standard K1=0.01, K2=0.03 — the same formulation
    torchmetrics' `StructuralSimilarityIndexMeasure` uses, so values are directly
    comparable to the original code's numbers.
    """
    channels = x.shape[1]
    window = _gaussian_window(window_size, sigma, channels, x.device, x.dtype)
    pad = window_size // 2

    mu_x = F.conv2d(x, window, padding=pad, groups=channels)
    mu_y = F.conv2d(y, window, padding=pad, groups=channels)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y

    sigma_x2 = F.conv2d(x * x, window, padding=pad, groups=channels) - mu_x2
    sigma_y2 = F.conv2d(y * y, window, padding=pad, groups=channels) - mu_y2
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=channels) - mu_xy

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    smap = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / \
           ((mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2))
    return smap.mean()


def psnr(x: torch.Tensor, y: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """Mean PSNR (dB) over a batch. Inputs (B, C, H, W) in [0, data_range]."""
    mse = ((x - y) ** 2).flatten(1).mean(dim=1).clamp_min(1e-12)
    return (10 * torch.log10(data_range ** 2 / mse)).mean()


# ---------------------------------------------------------------------- CLIP
class CLIPScorer:
    """CLIP ViT-B/32 via transformers (the OpenAI `clip` package is not installed)."""

    def __init__(self, device="cuda:0", model_id: str = "openai/clip-vit-base-patch32",
                 dtype: torch.dtype = torch.float32):
        from transformers import CLIPModel, CLIPTokenizer
        self.device = torch.device(device)
        self.model = CLIPModel.from_pretrained(model_id).to(self.device, dtype=dtype).eval()
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id)
        self.dtype = dtype
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073],
                                 device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711],
                                device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def embed_images(self, frames: torch.Tensor, batch_size: int = 32) -> torch.Tensor:
        """(N, 3, H, W) in [-1, 1] -> L2-normalised (N, D)."""
        out = []
        for i in range(0, frames.shape[0], batch_size):
            x = to_unit(frames[i:i + batch_size]).to(self.device, dtype=self.dtype)
            x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
            x = (x - self.mean) / self.std
            e = self.model.get_image_features(pixel_values=x)
            out.append(F.normalize(e, dim=-1))
        return torch.cat(out, dim=0)

    @torch.no_grad()
    def embed_text(self, prompts: Sequence[str]) -> torch.Tensor:
        tok = self.tokenizer(list(prompts), padding=True, truncation=True,
                             max_length=77, return_tensors="pt").to(self.device)
        return F.normalize(self.model.get_text_features(**tok), dim=-1)

    def clip_text(self, frames: torch.Tensor, prompt: str) -> float:
        """Mean cosine(frame, target prompt). Higher = the edit followed the prompt."""
        img = self.embed_images(frames)
        txt = self.embed_text([prompt])
        return (img @ txt.T).mean().item()

    def clip_directional(self, source: torch.Tensor, edited: torch.Tensor,
                         source_prompt: str, target_prompt: str) -> float:
        """Cosine between the image edit direction and the text edit direction.

        Rewards changing *what the prompt asked to change* rather than just
        looking like the target class.
        """
        src_img = self.embed_images(source)
        edit_img = self.embed_images(edited)
        n = min(src_img.shape[0], edit_img.shape[0])
        d_img = F.normalize(edit_img[:n] - src_img[:n], dim=-1)

        txt = self.embed_text([source_prompt, target_prompt])
        d_txt = F.normalize(txt[1:2] - txt[0:1], dim=-1)
        return (d_img @ d_txt.T).mean().item()

    def clip_frame_consistency(self, frames: torch.Tensor) -> float:
        """Mean cosine between consecutive frames' CLIP embeddings."""
        if frames.shape[0] < 2:
            return float("nan")
        e = self.embed_images(frames)
        return (e[:-1] * e[1:]).sum(dim=-1).mean().item()


# ------------------------------------------------------------- RAFT warp error
class WarpMetric:
    """Temporal consistency via optical flow taken from the SOURCE video."""

    def __init__(self, device="cuda:0"):
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        self.device = torch.device(device)
        weights = Raft_Large_Weights.DEFAULT
        self.model = raft_large(weights=weights, progress=False).to(self.device).eval()
        self.transforms = weights.transforms()

    @torch.no_grad()
    def warp_ssim(self, edited: torch.Tensor, source: torch.Tensor,
                  return_warped: bool = False):
        """Flow(source_t -> source_{t+1}) warps edit_t; SSIM against edit_{t+1}.

        Frames in [-1, 1]. Higher is better (1.0 = perfectly consistent motion).
        Returns nan with fewer than 2 frames.
        """
        src = to_unit(source).to(self.device)
        edt = to_unit(edited).to(self.device)
        n = min(src.shape[0], edt.shape[0])
        if n < 2:
            return (float("nan"), []) if return_warped else float("nan")

        h, w = src.shape[-2:]
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, h, device=self.device),
            torch.linspace(-1, 1, w, device=self.device), indexing="ij")
        base = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)

        total, pairs, warped_out = 0.0, 0, []
        for i in range(n - 1):
            f1, f2 = self.transforms(src[i:i + 1], src[i + 1:i + 2])
            flow = self.model(f1, f2)[-1]                       # (1, 2, H, W)

            flow = flow.permute(0, 2, 3, 1)
            flow = torch.stack((flow[..., 0] / ((w - 1.0) / 2.0),
                                flow[..., 1] / ((h - 1.0) / 2.0)), dim=-1)
            sampling_grid = base - flow                          # original convention

            warped = F.grid_sample(edt[i:i + 1], sampling_grid, mode="bilinear",
                                   padding_mode="border", align_corners=False)
            if return_warped:
                warped_out.append(warped.cpu())
            total += ssim(warped, edt[i + 1:i + 2], data_range=1.0).item()
            pairs += 1

        avg = total / pairs if pairs else float("nan")
        return (avg, warped_out) if return_warped else avg


# -------------------------------------------------------------------- bundle
@torch.no_grad()
def evaluate_clip(
    source: torch.Tensor,
    edited: torch.Tensor,
    source_prompt: str,
    target_prompt: str,
    reconstruction: Optional[torch.Tensor] = None,
    clip: Optional[CLIPScorer] = None,
    warp: Optional[WarpMetric] = None,
) -> Dict[str, float]:
    """All metrics for one (source, edit) pair. Frames in [-1, 1]."""
    out: Dict[str, float] = {}
    n = min(source.shape[0], edited.shape[0])
    src, edt = source[:n], edited[:n]

    if clip is not None:
        out["clip_text"] = clip.clip_text(edt, target_prompt)
        out["clip_directional"] = clip.clip_directional(src, edt, source_prompt, target_prompt)
        out["clip_frame"] = clip.clip_frame_consistency(edt)
        out["clip_text_source"] = clip.clip_text(src, source_prompt)

    if warp is not None:
        out["warp_ssim"] = warp.warp_ssim(edt, src)
        out["warp_ssim_source"] = warp.warp_ssim(src, src)   # upper bound for this clip

    u_src, u_edt = to_unit(src), to_unit(edt)
    out["structure_psnr"] = psnr(u_edt, u_src).item()
    out["structure_ssim"] = ssim(u_edt, u_src).item()

    if reconstruction is not None:
        rec = to_unit(reconstruction[:n])
        out["recon_psnr"] = psnr(rec, u_src).item()
        out["recon_ssim"] = ssim(rec, u_src).item()
        if clip is not None:
            out["recon_clip_frame"] = clip.clip_frame_consistency(reconstruction[:n])

    out["frames"] = float(n)
    return out


def aggregate(rows: List[Dict]) -> Dict[str, float]:
    """Unweighted mean of every key that is numeric and non-nan in *every* row.

    Rows also carry strings (video, prompts, mode) and possibly None — those are
    skipped rather than summed.
    """
    if not rows:
        return {}

    def numeric(v) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v

    keys = [k for k in rows[0] if all(k in r and numeric(r[k]) for r in rows)]
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}

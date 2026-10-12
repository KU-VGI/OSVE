"""Model loading for OSVE / DMD2.

`load_osve()` returns everything the inversion + editing pipeline needs:

    teacher (frozen DMD2 UNet) | encoder (trained inversion UNet, same arch)
    vae (fp32) | tokenizer | text_encoder | scheduler (LCM)

The teacher and the inversion encoder share the SD1.5 UNet architecture: the
encoder is initialised from the teacher and full-finetuned to map z_0 -> z_T.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional

import torch

from . import config as C


@dataclass
class OSVEModels:
    teacher: torch.nn.Module
    encoder: Optional[torch.nn.Module]
    vae: torch.nn.Module
    tokenizer: object
    text_encoder: torch.nn.Module
    scheduler: object
    device: torch.device
    dtype: torch.dtype
    vae_fast: Optional[torch.nn.Module] = None   # bf16 copy, for streaming decode

    def eval_(self) -> "OSVEModels":
        for m in (self.teacher, self.encoder, self.vae, self.text_encoder):
            if m is not None:
                m.eval().requires_grad_(False)
        return self


def _load_state_dict(path: str):
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    return torch.load(path, map_location="cpu")


def load_teacher_unet(device, dtype, base_model: str | None = None,
                      unet_weights: str | None = None):
    """Frozen one-step DMD2 SD1.5 UNet."""
    from diffusers import UNet2DConditionModel

    base_model = base_model or C.SD15_BASE
    unet_weights = unet_weights or C.resolve_dmd2_sd15_unet()

    cfg = UNet2DConditionModel.load_config(base_model, subfolder="unet")
    unet = UNet2DConditionModel.from_config(cfg)
    unet.load_state_dict(_load_state_dict(unet_weights))
    return unet.to(device, dtype=dtype)


def load_inversion_encoder(device, dtype, ckpt: str | None = None,
                           base_model: str | None = None,
                           init_from_teacher: torch.nn.Module | None = None):
    """Inversion encoder E_theta: z_0 -> z_T.

    With `ckpt`: load a trained encoder. Without it, initialise from the teacher
    (that is how training starts -- `unet_source = deepcopy(unet)` in the
    original script).
    """
    from diffusers import UNet2DConditionModel

    if ckpt is None:
        if init_from_teacher is None:
            raise ValueError("pass either ckpt= or init_from_teacher=")
        return copy.deepcopy(init_from_teacher).to(device, dtype=dtype)

    base_model = base_model or C.SD15_BASE
    cfg = UNet2DConditionModel.load_config(base_model, subfolder="unet")
    encoder = UNet2DConditionModel.from_config(cfg)
    encoder.load_state_dict(_load_state_dict(ckpt))
    return encoder.to(device, dtype=dtype)


def load_osve(
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.float16,
    base_model: str | None = None,
    teacher_weights: str | None = None,
    encoder_ckpt: str | None = None,
    load_encoder: bool = True,
    make_fast_vae: bool = False,
    scheduler_name: str = "lcm",
    verbose: bool = True,
) -> OSVEModels:
    from diffusers import AutoencoderKL, DDIMScheduler, LCMScheduler
    from transformers import CLIPTextModel, CLIPTokenizer

    base_model = base_model or C.SD15_BASE
    device = torch.device(device)
    ckpt = C.resolve_encoder_ckpt(encoder_ckpt) if load_encoder else None
    if verbose:
        print(f"[osve] loading DMD2 SD1.5 on {device} ({dtype}) ...")

    teacher = load_teacher_unet(device, dtype, base_model, teacher_weights)

    encoder = None
    if load_encoder:
        encoder = load_inversion_encoder(device, dtype, ckpt=ckpt, base_model=base_model)

    # The VAE stays fp32: fp16 encode of real frames is visibly lossy here.
    vae = AutoencoderKL.from_pretrained(base_model, subfolder="vae").to(device, dtype=torch.float32)
    vae_fast = copy.deepcopy(vae).to(dtype=torch.bfloat16) if make_fast_vae else None

    tokenizer = CLIPTokenizer.from_pretrained(base_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base_model, subfolder="text_encoder").to(
        device, dtype=dtype)

    if scheduler_name == "lcm":
        scheduler = LCMScheduler.from_pretrained(base_model, subfolder="scheduler")
    elif scheduler_name == "ddim":
        scheduler = DDIMScheduler.from_pretrained(base_model, subfolder="scheduler")
    else:
        raise ValueError(f"unknown scheduler {scheduler_name}")

    models = OSVEModels(
        teacher=teacher, encoder=encoder, vae=vae, tokenizer=tokenizer,
        text_encoder=text_encoder, scheduler=scheduler, device=device, dtype=dtype,
        vae_fast=vae_fast,
    )
    if verbose:
        print("[osve] models ready.")
    return models

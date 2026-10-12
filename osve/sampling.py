"""One-step sampling primitives for OSVE.

Lifted verbatim (behaviour-preserving) from the original `utils.py` of the ICLR
tree so that checkpoints trained with it stay reproducible. Only dead code was
dropped and type hints / docstrings added.

Two step functions exist and the difference matters:

  step(...)      -> x0 prediction at timestep t   (DDIM with alpha_prev = 1)
  step_prev(...) -> DDIM step to t_prev, default t_prev = 0

`alphas_cumprod[0] = 0.99915`, so `step_prev` is *almost* but not exactly `step`.
The original training script mixes the two (see osve/losses.py and
docs/PAPER_MAP.md); that quirk is preserved behind a flag rather than silently
"fixed", because the released checkpoints were trained with it.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
from PIL import Image


# --------------------------------------------------------------------- text
def encode_prompt(
    tokenizer,
    text_encoder,
    prompt=None,
    do_classifier_free_guidance: bool = False,
    num_images_per_prompt: int = 1,
    device: str | torch.device = "cuda",
):
    """CLIP text encoding, matching the diffusers SD1.5 convention."""
    text_inputs = tokenizer(
        prompt,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    prompt_embeds = text_encoder(text_inputs.input_ids.to(device), attention_mask=None)[0]

    bs_embeds, seq_len, _ = prompt_embeds.shape
    prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(bs_embeds * num_images_per_prompt, seq_len, -1)

    negative_prompt_embeds = None
    if do_classifier_free_guidance:
        negative_text_inputs = tokenizer(
            "",
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        negative_prompt_embeds = text_encoder(
            negative_text_inputs.input_ids.to(device), attention_mask=None)[0]
        negative_prompt_embeds = negative_prompt_embeds.repeat(1, num_images_per_prompt, 1)
        negative_prompt_embeds = negative_prompt_embeds.view(
            bs_embeds * num_images_per_prompt, seq_len, -1)

    return prompt_embeds, negative_prompt_embeds


def _prepare_negative_prompt_embeds(tokenizer, text_encoder, prompt_embeds,
                                    negative_prompt_embeds=None):
    if negative_prompt_embeds is None:
        batch_size = prompt_embeds.shape[0]
        negative_prompt_embeds, _ = encode_prompt(
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            prompt=[""] * batch_size,
            do_classifier_free_guidance=False,
            device=prompt_embeds.device,
        )
    if negative_prompt_embeds.shape[0] == 1 and prompt_embeds.shape[0] != 1:
        negative_prompt_embeds = negative_prompt_embeds.expand(prompt_embeds.shape[0], -1, -1)
    return negative_prompt_embeds.to(device=prompt_embeds.device, dtype=prompt_embeds.dtype)


# --------------------------------------------------------------------- steps
def step(scheduler, noise_pred, t, latents):
    """x0 prediction (epsilon parameterisation)."""
    alpha_prod_t = scheduler.alphas_cumprod[t]
    beta_prod_t = 1 - alpha_prod_t
    return (latents - beta_prod_t ** 0.5 * noise_pred) / alpha_prod_t ** 0.5


def step_prev(scheduler, noise_pred, t, latents, t_prev=None):
    """Deterministic (eta = 0) DDIM step from t to t_prev (default t_prev = 0)."""
    alpha_prod_t = scheduler.alphas_cumprod[t]
    alpha_prod_t_prev = (scheduler.alphas_cumprod[0] if t_prev is None
                         else scheduler.alphas_cumprod[t_prev])
    beta_prod_t = 1 - alpha_prod_t

    pred_original_sample = (latents - beta_prod_t ** 0.5 * noise_pred) / alpha_prod_t ** 0.5
    pred_sample_direction = (1 - alpha_prod_t_prev) ** 0.5 * noise_pred
    return alpha_prod_t_prev ** 0.5 * pred_original_sample + pred_sample_direction


# -------------------------------------------------------------------- sample
def _decode(vae, latents, return_type: str):
    if return_type == "pt":
        return latents
    decoded = vae.decode(latents / vae.config.scaling_factor, return_dict=False)[0]
    if return_type == "decoded":
        return decoded
    decoded = (decoded / 2 + 0.5).clamp(0, 1)
    decoded = decoded.cpu().permute(0, 2, 3, 1).float().numpy()
    if len(decoded) == 3:
        decoded = decoded[None, ...]
    decoded = (decoded * 255).astype(np.uint8)
    return [Image.fromarray(decoded[i]) for i in range(len(decoded))]


def sample(
    unet,
    tokenizer,
    text_encoder,
    scheduler,
    vae,
    latents,
    prompt=None,
    guidance_scale: float = 1.0,
    prompt_embeds: Optional[torch.Tensor] = None,
    negative_prompt_embeds: Optional[torch.Tensor] = None,
    timesteps: Sequence[int] = (999,),
    guidance_rescale: float = 0.0,
    return_type: str = "pil",
    prev: bool = True,
):
    """One-step (or few-step, via `timesteps`) generation from `latents`.

    `prev=True` uses `step_prev`, `prev=False` uses `step`. NOTE: pass real
    booleans -- the original code passed the strings "True"/"False", both of
    which are truthy.
    """
    do_classifier_free_guidance = guidance_scale > 1.0

    if prompt is None:
        prompt = ""

    if prompt_embeds is None:
        device = latents.device if latents is not None else "cuda"
        prompt_embeds, negative_prompt_embeds = encode_prompt(
            tokenizer=tokenizer, text_encoder=text_encoder, prompt=prompt,
            do_classifier_free_guidance=do_classifier_free_guidance, device=device)
    elif do_classifier_free_guidance:
        negative_prompt_embeds = _prepare_negative_prompt_embeds(
            tokenizer, text_encoder, prompt_embeds, negative_prompt_embeds)

    if do_classifier_free_guidance:
        prompt_embeds = torch.cat([prompt_embeds, negative_prompt_embeds], dim=0)

    if latents is None:
        latents = torch.randn(1, 4, 64, 64, device="cuda")

    for t in timesteps:
        latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
        noise_pred = unet(latent_model_input, t, encoder_hidden_states=prompt_embeds)[0]

        if do_classifier_free_guidance:
            noise_pred_cond, noise_pred_uncond = noise_pred.chunk(2, dim=0)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
            if guidance_rescale > 0:
                std_cond = noise_pred_cond.std(dim=list(range(1, noise_pred_cond.ndim)), keepdim=True)
                std_cfg = noise_pred.std(dim=list(range(1, noise_pred.ndim)), keepdim=True)
                noise_pred = (guidance_rescale * (noise_pred * (std_cond / std_cfg))
                              + (1 - guidance_rescale) * noise_pred)

        latents = (step_prev(scheduler, noise_pred, t, latents) if prev
                   else step(scheduler, noise_pred, t, latents))

    return _decode(vae, latents, return_type)

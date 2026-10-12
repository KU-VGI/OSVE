"""OSVE training objectives: reconstruction + Structure-Aware Editing (SAE).

Notation (all in latent space, one-step generator G frozen):

    z_T      ~ N(0, I)
    z_0      = G(z_T,     c)          "aligned pair" -- a clean sample and the
    z_T_hat  = E(z_0, t=999, c)        exact noise that produced it
    z_0_hat  = G(z_T_hat, c)

    L_recon  = || z_0_hat - z_0 ||^2

SAE additionally perturbs the conditioning (c -> c~) and asks the *inverted*
noise to behave like the true noise under that changed condition:

    z_0_edit     = G(z_T,     c~)
    z_0_hat_edit = G(z_T_hat, c~)
    L_sae        = || z_0_hat_edit - z_0_edit ||^2

Without L_sae the encoder is free to land on a z_T_hat that reconstructs
perfectly but sits off the Gaussian manifold, so it falls apart the moment the
prompt changes -- which is exactly what editing does. L_sae is what makes the
predicted noise editable, and is what preserves source geometry after the edit.

The perturbation c~ is uniform noise added to content tokens only (BOS and EOS
are left alone), scaled by `token_perturbation_lambda` (paper default 0.1).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def perturb_prompt_embeds(
    prompt_embeds: torch.Tensor,
    prompts,
    tokenizer,
    lam: float = 0.1,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """c -> c~ : add U(0,1)*lam noise to content tokens, keep BOS/EOS intact.

    Uniform (not Gaussian) noise, matching the original implementation.
    """
    if lam <= 0:
        return prompt_embeds

    b, seq_len, _ = prompt_embeds.shape
    inputs = tokenizer(
        prompts, padding="max_length", max_length=seq_len, truncation=True,
        return_tensors="pt", return_attention_mask=True,
    )
    attention_mask = inputs["attention_mask"].to(prompt_embeds.device, dtype=torch.bool)

    mask = attention_mask.clone()
    mask[:, 0] = False                                   # BOS
    end_idx = attention_mask.sum(dim=1) - 1              # EOS
    valid = end_idx >= 0
    if valid.any():
        rows = torch.arange(b, device=prompt_embeds.device)
        mask[rows[valid], end_idx[valid]] = False

    noise = torch.rand(prompt_embeds.shape, device=prompt_embeds.device,
                       dtype=prompt_embeds.dtype, generator=generator)
    return prompt_embeds + noise * mask.unsqueeze(-1) * lam


def recon_loss(z_0_hat: torch.Tensor, z_0: torch.Tensor, loss_type: str = "mse") -> torch.Tensor:
    if loss_type == "l1":
        return F.l1_loss(z_0_hat, z_0)
    return F.mse_loss(z_0_hat, z_0)


def sae_loss(z_0_hat_edit: torch.Tensor, z_0_edit: torch.Tensor,
             loss_type: str = "mse") -> torch.Tensor:
    if loss_type == "l1":
        return F.l1_loss(z_0_hat_edit, z_0_edit)
    return F.mse_loss(z_0_hat_edit, z_0_edit)


def lpips_loss(lpips_fn, resize, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Optional perceptual term on decoded images (ablation only)."""
    return lpips_fn(resize(a), resize(b)).mean()

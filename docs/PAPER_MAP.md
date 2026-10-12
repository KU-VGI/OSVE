# Paper → code map

Paper: *OSVE: One Step Video Editing with One Step Diffusion Models*
(Habin Lim, Gyeong-Moon Park), [arXiv:2607.19895](https://arxiv.org/abs/2607.19895).

| Paper component | Code | Notes |
|---|---|---|
| Single-step inversion encoder `E_theta` | `osve/models.py: load_inversion_encoder`, `osve/ufe.py: invert_frames` | SD1.5 UNet, initialised from the DMD2 teacher, queried at a fixed `t = 999` |
| Frozen one-step generator `G` | `osve/models.py: load_teacher_unet`, `osve/sampling.py: sample` | DMD2 SD1.5, `fid8.35 checkpoint_model_041000` |
| Structure-Aware Editing (SAE) loss | `osve/losses.py`, `train_inversion_encoder.py` | token perturbation + edit-consistency MSE |
| Unified-Frame Editing (UFE) | `osve/tiling.py`, `osve/ufe.py: generate_fixed_grid` | frame latents concatenated into one canvas → self-attention becomes cross-frame attention |
| Long video: sliding window + anchor | `osve/ufe.py: generate_sliding_grid` | reflect padding, centre-crop of each window, one global anchor column |
| Anchor frame selection | `osve/anchor.py` | pixel centroid / pixel medoid / DINOv2 medoid / CLIP / hybrid |
| Framewise ablation (no UFE) | `osve/ufe.py: generate_framewise` | |

---

## Training objective

With the generator `G` frozen and prompts `c` drawn from JourneyDB:

```
z_T      ~ N(0, I)
z_0      = G(z_T,     c)          # aligned pair: a clean sample and the exact
z_T_hat  = E(z_0, t=999, c)       # noise that produced it — no real images needed
z_0_hat  = G(z_T_hat, c)

L_recon  = || z_0_hat - z_0 ||^2

c~       = c + lambda * U(0,1) on content tokens only (BOS/EOS untouched)
z_0_edit     = G(z_T,     c~)
z_0_hat_edit = G(z_T_hat, c~)
L_sae    = || z_0_hat_edit - z_0_edit ||^2

L = lambda_recon * L_recon + lambda_sae * L_sae      # 1.0, 1.0; lambda = 0.1
```

Why SAE matters: `L_recon` alone is satisfied by any `z_T_hat` that happens to
round-trip, including points far off the Gaussian manifold `G` was trained on.
Such a point reconstructs perfectly and then falls apart the moment the
conditioning changes — which is exactly what editing does. `L_sae` asks the
inverted noise to keep behaving like *real* noise under a perturbed prompt, which
is what preserves source geometry through an edit.

Gradient flow: `z_0` and `z_0_edit` are computed under `no_grad` (they depend only
on the sampled `z_T`); gradients reach `E_theta` by backpropagating through the
frozen `G` from `z_0_hat` and `z_0_hat_edit`.

Original flags (`train.sh`) → new flags:

| original | here |
|---|---|
| `--loss_recon` | `--loss_recon` (default on) |
| `--loss_edit --loss_edit_recon` | `--loss_sae` |
| `--token_perturbation --token_perturbation_lambda 0.1` | `--token_perturbation_lambda 0.1` (implied by `--loss_sae`) |
| `--backbone DMD2` | implicit — this tree is DMD2-only |
| `--update_scheme full_finetune` | same |
| `--loss_edit_lpips` | not ported (ablation only; needs `lpips`, hook is in `osve/losses.py`) |

---

## Inference

```
per frame:   z_0 = VAE(x_0)                       -> z_T_hat = E(z_0, 999, c_src)
per window:  canvas = tile(z_T_hat[i:i+W], R, C)
             x_0_hat = VAE^-1( G(canvas, c_tgt) )
             frames  = untile(x_0_hat, R, C)
```

Sliding window, `window = R*C`, `pad = (window - stride) / 2`:

1. Reflect-pad the latent sequence by `pad` on both ends.
2. Slide with step `stride`; each window is tiled and generated in one pass.
3. Keep only `untiled[pad : pad + stride]` — every kept frame therefore had
   `pad` frames of context on both sides inside the same canvas.
4. With `--use_anchor`, one fixed anchor latent is prepended to each window
   (the grid grows by one column, `tile_with_growing_grid`) and removed after
   untiling, so far-apart windows stay tied to a common appearance.

Guidance: reconstruction uses `guidance_scale = 0.0`, editing `1.0`. Both are
`<= 1.0`, so classifier-free guidance is off in either case — the edit signal
comes entirely from the target prompt embedding, not from CFG.

---

## The `prev` quirk

`osve/sampling.py` has two step functions:

```
step(...)       x0 prediction at t                       alpha_prev = 1
step_prev(...)  DDIM step to t_prev (default 0)          alpha_prev = alphas_cumprod[0] = 0.99915
```

The original training script called the sampler with the **strings** `"True"` and
`"False"`. Both are truthy in Python, so every call except the one producing `z_0`
(which passed the real boolean `False`) took the `step_prev` branch:

| quantity | original `prev=` | branch actually taken |
|---|---|---|
| `z_0` | `False` (bool) | `step` |
| `z_0_hat` | `"True"` | `step_prev` |
| `z_0_edit` | `"True"` | `step_prev` |
| `z_0_hat_edit` | `"False"` (str) | `step_prev` |

The difference is small (`sqrt(0.99915) ≈ 0.99957` scaling plus a `0.029 * eps`
term) but it is a systematic asymmetry between the recon target `z_0` and the
prediction `z_0_hat`. It is preserved behind `--legacy_prev` (default on) so
existing checkpoints stay reproducible; `--no-legacy_prev` makes all four calls
use `step`, matching the equations above.

Inference is unaffected: `osve/ufe.py` always generates with `prev=False`, which
is what the notebooks did.

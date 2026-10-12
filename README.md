# OSVE — One Step Video Editing with One Step Diffusion Models

OSVE edits videos with a **DMD2 SD1.5 text-to-image model**. A learned one-step
inversion encoder maps each source frame to noise. Unified-Frame Editing (UFE)
tiles those latents into a shared canvas and edits them with one generator step
per window, conditioned on a target text prompt.

This repository contains the **DMD2 SD1.5 image-model version only**: video
editing, inversion-encoder training, evaluation, and interactive demos. It does
not contain the separate Wan/rCM/AnyFlow text-to-video experiments or the SDXL
multi-step extensions.

Paper: *OSVE: One Step Video Editing with One Step Diffusion Models*,
Habin Lim and Gyeong-Moon Park — [arXiv:2607.19895](https://arxiv.org/abs/2607.19895).

## Installation

Use Python 3.10 and an NVIDIA GPU with a compatible CUDA driver. The source
workspace uses PyTorch 2.4.0, CUDA 12.1, and Diffusers 0.35.2.

```bash
git clone https://github.com/KU-VGI/OSVE.git
cd OSVE
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.0 torchvision==0.19.0 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt

# Also install these packages for the browser/Gradio demos:
python -m pip install -r requirements-demo.txt
```

Run commands from the repository root. Shell launchers use the active environment's
`python`; set `PYTHON=/path/to/python` to override it.

## Model weights

**A trained OSVE inversion encoder is required for editing. Its weights are not
included in this Git repository, and this release does not provide a hosted
encoder download.** Use an existing DMD2 SD1.5 OSVE checkpoint or train one with
the instructions below. DMD2 generator weights alone cannot replace the encoder.

| Component | Default | Override |
| --- | --- | --- |
| SD1.5 VAE, CLIP, UNet configuration and scheduler | `stable-diffusion-v1-5/stable-diffusion-v1-5` on Hugging Face | `OSVE_SD15_BASE` |
| Frozen one-step DMD2 generator | Official `tianweiy/DMD2` checkpoint, downloaded automatically | `OSVE_DMD2_SD15_UNET` |
| Trained inversion encoder | `checkpoints/encoder.pt` | `OSVE_ENCODER_CKPT` |
| JourneyDB prompt list | `data/journey_DB.txt` | `OSVE_JOURNEYDB_PROMPTS` |
| LAION prompt CSV | `data/laion.csv` | `OSVE_LAION_PROMPTS` |

The exact DMD2 generator filename is recorded in [`osve/config.py`](osve/config.py).
For example, point to your existing trained encoder:

```bash
export OSVE_ENCODER_CKPT=/path/to/trained_encoder.pt
# Optional: use an already downloaded generator instead of downloading it.
# export OSVE_DMD2_SD15_UNET=/path/to/pytorch_model.bin
```

The source presentation demo used a reconstruction-only encoder continued to
65,000 updates; that checkpoint is separate from the recon+SAE training recipe.
To reproduce its behavior, select those same weights explicitly. Checkpoints,
prompt datasets, caches, and generated videos are excluded from version control.

## Edit a video

```bash
python edit_video.py \
  --video examples/wolf.mp4 \
  --source_prompt "wolf" \
  --target_prompt "a husky dog" \
  --mode sliding --grid_cols 7 --stride 5 --max_frames 40 \
  --save_source --save_reconstruction \
  --output_dir outputs/wolf_to_husky
```

Use `--encoder_ckpt /path/to/encoder.pt` instead of the environment variable if
preferred. Multiple `--target_prompt` values reuse the same source inversion.
The output folder contains edited videos and run summaries.

| Mode/option | Behavior |
| --- | --- |
| `--mode framewise` | Edit each frame independently; UFE ablation |
| `--mode fixed` | Tile non-overlapping groups of frames |
| `--mode sliding` | Tile overlapping windows and retain their center frames |
| `--grid_rows`, `--grid_cols`, `--stride` | Configure the latent canvas and retained frames; window minus stride must be even |
| `--use_anchor --anchor_strategy pixel-m` | Add a shared anchor frame for long clips |
| `--tasks_json tasks.json` | Process a list of video/source/target editing tasks |

`python edit_video.py --help` lists all options. OpenAI CLIP is an optional
additional dependency for `clip`/`hybrid` anchor selection; install it with
`python -m pip install git+https://github.com/openai/CLIP.git` if needed.

As a library:

```python
from osve import load_osve, run_edit, video_to_tensor, tensor_to_video

models = load_osve(device="cuda:0").eval_()
frames, fps = video_to_tensor("examples/wolf.mp4", max_frames=40)
result = run_edit(models, frames, "wolf", "a husky dog",
                  mode="sliding", grid_cols=7, stride=5)
tensor_to_video(result["edited"], "edited.mp4", fps)
# Reuse result["z_T_hats"] as z_T_hats=... for another target prompt.
```

## Interactive demos

```bash
# Interactive clip editor with progressive playback and frame/noise visualization
bash scripts/run_stage_demo.sh
# Open http://127.0.0.1:7874

# Simpler Gradio upload/edit interface
bash scripts/run_demo.sh
# Open http://127.0.0.1:7862
```

The stage demo includes Wolf, Watchtower, and Music source clips. Choose a clip,
enter an English target prompt, and adjust Window/Stride. Source inversion is
cached; each requested edit runs the generator again. Temporal stabilization is
on by default and can be toggled in Options. Downloads contain the same filtered
frames shown during playback.

Defaults: 40 source frames, 512 × 512 output, a 7-frame window with stride 5,
FP16 generator/encoder, and FP32 VAE. Uploads accept up to 64 MB and use the first
40 frames. One edit runs at a time. This is interactive prerecorded-clip editing;
latency depends on the GPU, checkpoint, window, prompt guidance, and startup caches.

Pass `--encoder-ckpt /path/to/encoder.pt` to `stage_demo.py` to select its encoder.
`live_demo.py` provides an additional compact interface. On a remote server,
forward the demo port to your computer. First use needs model downloads; set
`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` only after caching all required models.

## Train the inversion encoder

Training synthesizes image/noise pairs with the frozen DMD2 generator and needs
**text prompts only**. Supply your own prompt list, one caption per line:

```bash
export OSVE_JOURNEYDB_PROMPTS=/path/to/journey_DB.txt

# Reconstruction + Structure-Aware Editing (SAE), single GPU
bash scripts/train_dmd2_sae.sh

# Two GPUs: batch size is per GPU (2 × 8 = global batch 16)
GPUS=0,1 BATCH_SIZE=8 bash scripts/train_dmd2_sae_2gpu.sh

# Reconstruction-only ablation
bash scripts/train_dmd2_recon_only.sh
```

The two-GPU launcher otherwise defaults to batch 3 per GPU, FP32, and 200,000
updates. Inspect its options before a full training run. `--prompt_file` selects
a different text/CSV file directly; `--dataset laion` uses the LAION CSV default.
The CLI reads the first CSV column as the caption; text input should have no header.

Training writes periodic `*_unet.pt` files, `final_unet.pt`, and a resumable
`state.pt` under its output directory. Set `OSVE_ENCODER_CKPT` to a saved full
UNet checkpoint for inference. The optional `--update_scheme lora` and `--wandb`
paths need `peft` and `wandb`, respectively; the standard recipe uses neither.

```bash
# Resume weights only; optimizer moments start fresh.
bash scripts/train_dmd2_recon_only.sh --resume /path/to/49000_unet.pt \
  --start_step 49000 --iter 100000 --dtype fp32 --update_layers ver3 \
  --output_dir outputs/continued

# Resume training state instead (do not also pass --start_step).
python train_inversion_encoder.py --resume_state /path/to/state.pt \
  --prompt_file /path/to/prompts.txt --loss_recon --loss_sae
```

`--legacy_prev` is enabled by default to preserve the original sampler's training
behavior. See [`docs/PAPER_MAP.md`](docs/PAPER_MAP.md) for the equations, code map,
and the effect of `--no-legacy_prev`.

## Evaluation and checks

```bash
python evaluate.py --run_dir outputs/wolf_to_husky
CUDA_VISIBLE_DEVICES="" python scripts/verify_temporal_filter.py
python -m compileall -q osve *.py scripts
```

Evaluation reports CLIP text/directional alignment, source-flow warp SSIM,
SSIM, and PSNR. Metrics require the appropriate source/reconstruction outputs;
use `--save_source --save_reconstruction` when creating the run. Encoder A/B
comparisons are available through `scripts/eval_ab_encoders.sh`.

## Layout

```text
osve/                       DMD2 models, sampling, UFE, losses, video I/O, demo assets
edit_video.py               video editing CLI
train_inversion_encoder.py  inversion-encoder training CLI (single GPU / DDP)
evaluate.py                 editing metrics
diagnose_encoder.py         encoder diagnostics
stage_demo.py               progressive browser demo
live_demo.py                compact browser demo
demo_app.py                 Gradio demo
scripts/                    portable launchers and temporal-filter checks
examples/                   small source clips and stage-demo assets
docs/                       method mapping and source provenance
```

See [`docs/PROVENANCE.md`](docs/PROVENANCE.md) for the scope of this code release.
Code is covered by the existing [MIT license](LICENSE). Pretrained models,
datasets, and example media retain their upstream terms. Bundled DejaVu fonts
include their [license](examples/stage/LICENSE_DEJAVU).

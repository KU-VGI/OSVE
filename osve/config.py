"""Portable paths and defaults for the DMD2 SD1.5 text-to-image backbone."""

from __future__ import annotations

import os
from pathlib import Path

OSVE_ROOT = Path(__file__).resolve().parent.parent
MODEL_ROOT = Path(os.environ.get("OSVE_MODEL_ROOT", OSVE_ROOT / "models")).expanduser()

SD15_BASE = os.environ.get(
    "OSVE_SD15_BASE", "stable-diffusion-v1-5/stable-diffusion-v1-5")

# Frozen one-step DMD2 SD1.5 generator; download from the Hub if not stored locally.
DMD2_SD15_UNET = Path(os.environ.get(
    "OSVE_DMD2_SD15_UNET", MODEL_ROOT / "dmd2_sd15/pytorch_model.bin")).expanduser()
DMD2_HF_REPO = "tianweiy/DMD2"
DMD2_HF_FILE = (
    "model/sdv1.5/laion6.25_sd_baseline_8node_guidance1.75_lr5e-7_seed10_"
    "dfake10_diffusion1000_gan1e-3_resume_fid8.35_checkpoint_model_041000/"
    "pytorch_model.bin"
)

# A separately trained OSVE inversion encoder is required for video editing.
# Generator weights alone are not an inversion encoder.
DEFAULT_ENCODER_CKPT = Path(os.environ.get(
    "OSVE_ENCODER_CKPT", OSVE_ROOT / "checkpoints/encoder.pt")).expanduser()

JOURNEYDB_PROMPTS = Path(os.environ.get(
    "OSVE_JOURNEYDB_PROMPTS", OSVE_ROOT / "data/journey_DB.txt")).expanduser()
LAION_PROMPTS = Path(os.environ.get(
    "OSVE_LAION_PROMPTS", OSVE_ROOT / "data/laion.csv")).expanduser()
OUTPUT_ROOT = Path(os.environ.get("OSVE_OUTPUT_ROOT", OSVE_ROOT / "outputs")).expanduser()
EXAMPLE_VIDEO = OSVE_ROOT / "examples/wolf.mp4"

ENCODER_TIMESTEP = 999
LATENT_SIZE = 64
LATENT_CHANNELS = 4


def resolve_dmd2_sd15_unet() -> str:
    """Use local DMD2 weights, or download the official one-step checkpoint."""
    if DMD2_SD15_UNET.is_file():
        return str(DMD2_SD15_UNET)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(DMD2_HF_REPO, DMD2_HF_FILE)


def resolve_encoder_ckpt(ckpt: str | Path | None = None) -> str:
    """Validate the trained encoder before downloading/loading other models."""
    path = Path(ckpt if ckpt is not None else DEFAULT_ENCODER_CKPT).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"OSVE inversion encoder not found: {path}. "
            "Place trained weights at checkpoints/encoder.pt, set OSVE_ENCODER_CKPT, "
            "or pass an encoder checkpoint explicitly. See README.md (Model weights)."
        )
    return str(path)

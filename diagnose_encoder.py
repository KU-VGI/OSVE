#!/usr/bin/env python
"""Diagnose inversion encoders: training-distribution fidelity vs real frames.

`evaluate.py` scores finished edits. This scores the encoder itself, which
separates two very different failure modes:

  * bad on teacher-generated latents  -> the encoder is simply undertrained or
    the training recipe is wrong
  * good on synthetic, bad on real    -> a generalisation gap, because training
    only ever sees `z_0 = G(z_T, c)` and inference feeds it `VAE(real frame)`

It also reports weight drift from the frozen teacher per parameter group, which
is how `--update_layers ver3` (attention frozen) shows up: exactly 0.000 %.

    python diagnose_encoder.py \
        --ckpt shipped=<path>/49000_unet.pt \
        --ckpt sae15k=outputs/abl_sae_ver3_.../015000_unet.pt

Pass `--ckpt LABEL=PATH` repeatedly; `--ckpt LABEL=default` uses the checkpoint
`osve/config.py` resolves.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from osve import config as C
from osve.data import PromptTextDataset
from osve.metrics import psnr, ssim, to_unit
from osve.models import load_inversion_encoder, load_osve
from osve.sampling import encode_prompt, sample
from osve.video_io import video_to_tensor

GROUPS = [
    ("self-attn (attn1)", lambda n: "attn1." in n),
    ("cross-attn (attn2)", lambda n: "attn2." in n),
    ("transformer other", lambda n: any(s in n for s in ("ff.", "proj_in", "proj_out", ".norm"))),
    ("time embedding", lambda n: "time_emb" in n),
    ("conv / resnet", lambda n: "conv" in n or "resnets" in n),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", action="append", required=True, metavar="LABEL=PATH",
                   help="repeatable; PATH may be 'default'")
    p.add_argument("--video", type=str, default=str(C.EXAMPLE_VIDEO))
    p.add_argument("--video_prompt", type=str, default="wolf")
    p.add_argument("--num_prompts", type=int, default=16)
    p.add_argument("--max_frames", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_drift", action="store_true", help="skip weight-drift table")
    p.add_argument("--out", type=str, default=None, help="write JSON here")
    return p.parse_args()


@torch.no_grad()
def roundtrip(m, encoder, prompts: List[str], x_real: torch.Tensor,
              video_prompt: str, batch_size: int, seed: int) -> Dict[str, float]:
    dev, dt = m.device, m.dtype
    out: Dict[str, float] = {}

    # ---- training distribution: z_0 produced by the teacher itself ----
    emb, _ = encode_prompt(tokenizer=m.tokenizer, text_encoder=m.text_encoder,
                           prompt=prompts, do_classifier_free_guidance=False, device=dev)
    g = torch.Generator(device=dev).manual_seed(seed)
    z_T = torch.randn(len(prompts), C.LATENT_CHANNELS, C.LATENT_SIZE, C.LATENT_SIZE,
                      device=dev, dtype=dt, generator=g)

    mses, ref, hat = [], [], []
    for i in range(0, len(prompts), batch_size):
        e, z = emb[i:i + batch_size], z_T[i:i + batch_size]
        z0 = sample(m.teacher, m.tokenizer, m.text_encoder, m.scheduler, m.vae, z,
                    prompt_embeds=e, guidance_scale=1.0, return_type="pt", prev=False)
        z_T_hat = encoder(z0, C.ENCODER_TIMESTEP, encoder_hidden_states=e)[0]
        z0_hat = sample(m.teacher, m.tokenizer, m.text_encoder, m.scheduler, m.vae, z_T_hat,
                        prompt_embeds=e, guidance_scale=1.0, return_type="pt", prev=False)
        mses.append(F.mse_loss(z0_hat.float(), z0.float()).item())
        ref.append(m.vae.decode(z0.float() / m.vae.config.scaling_factor,
                                return_dict=False)[0].cpu())
        hat.append(m.vae.decode(z0_hat.float() / m.vae.config.scaling_factor,
                                return_dict=False)[0].cpu())
        out["zT_std_synth"] = z_T_hat.float().std().item()

    a = torch.cat(ref).clamp(-1, 1)
    b = torch.cat(hat).clamp(-1, 1)
    out["synth_latent_mse"] = sum(mses) / len(mses)
    out["synth_psnr"] = psnr(to_unit(b), to_unit(a)).item()
    out["synth_ssim"] = ssim(to_unit(b), to_unit(a)).item()

    # ---- real frames ----
    emb_r, _ = encode_prompt(tokenizer=m.tokenizer, text_encoder=m.text_encoder,
                             prompt=video_prompt, do_classifier_free_guidance=False,
                             device=dev)
    rec = []
    for i in range(0, x_real.shape[0], batch_size):
        xb = x_real[i:i + batch_size].to(dev)
        z0 = m.vae.encode(xb.float()).latent_dist.sample() * m.vae.config.scaling_factor
        e = emb_r.expand(xb.shape[0], -1, -1)
        z_T_hat = encoder(z0.to(dt), C.ENCODER_TIMESTEP, encoder_hidden_states=e)[0]
        z0_hat = sample(m.teacher, m.tokenizer, m.text_encoder, m.scheduler, m.vae, z_T_hat,
                        prompt_embeds=e, guidance_scale=1.0, return_type="pt", prev=False)
        rec.append(m.vae.decode(z0_hat.float() / m.vae.config.scaling_factor,
                                return_dict=False)[0].cpu())
        out["zT_std_real"] = z_T_hat.float().std().item()

    r = torch.cat(rec).clamp(-1, 1)
    n = r.shape[0]
    out["real_psnr"] = psnr(to_unit(r), to_unit(x_real[:n])).item()
    out["real_ssim"] = ssim(to_unit(r), to_unit(x_real[:n])).item()
    return out


def weight_drift(ckpt_path: str) -> Dict[str, float]:
    """Relative L2 distance from the frozen teacher, per parameter group (%).

    The teacher is cast to the checkpoint's dtype first. Without that, a bf16
    checkpoint shows ~0.17 % "drift" on parameters that were never trained —
    that is the fp32→bf16 rounding error at save time, not learning, and it is
    identical across runs.
    """
    teacher = torch.load(C.resolve_dmd2_sd15_unet(), map_location="cpu")
    sd = torch.load(ckpt_path, map_location="cpu")
    acc = {name: [0.0, 0.0] for name, _ in GROUPS}
    for k, v in sd.items():
        t = teacher.get(k)
        if t is None or not v.is_floating_point():
            continue
        t = t.to(v.dtype)                     # remove the pure-casting component
        for name, match in GROUPS:
            if match(k):
                acc[name][0] += (v.float() - t.float()).norm().item() ** 2
                acc[name][1] += t.float().norm().item() ** 2
                break
    del teacher, sd
    return {name: (100 * (d ** 0.5) / (b ** 0.5) if b > 0 else float("nan"))
            for name, (d, b) in acc.items()}


def print_table(title: str, labels: List[str], rows: Dict[str, List[float]]) -> None:
    w = max(max(len(l) for l in labels), 10) + 2
    header = title.ljust(20) + "".join(l.rjust(w) for l in labels)
    print("\n" + header)
    print("-" * len(header))
    for k, vals in rows.items():
        print(k.ljust(20) + "".join(f"{v:.4f}".rjust(w) for v in vals))


def main() -> None:
    args = parse_args()
    pairs = []
    for spec in args.ckpt:
        if "=" not in spec:
            raise SystemExit(f"--ckpt needs LABEL=PATH, got {spec!r}")
        label, path = spec.split("=", 1)
        pairs.append((label, str(C.DEFAULT_ENCODER_CKPT) if path == "default" else path))

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    m = load_osve(device=args.device, dtype=dtype, load_encoder=False, verbose=True)
    prompts = PromptTextDataset(C.JOURNEYDB_PROMPTS, length=args.num_prompts,
                                quiet=True).prompts
    x_real, _ = video_to_tensor(args.video, max_frames=args.max_frames)

    results = {}
    for label, path in pairs:
        print(f"[osve] {label}: {path}")
        enc = load_inversion_encoder(m.device, dtype, ckpt=path).eval().requires_grad_(False)
        results[label] = roundtrip(m, enc, prompts, x_real, args.video_prompt,
                                   args.batch_size, args.seed)
        del enc
        torch.cuda.empty_cache()
        if not args.no_drift:
            results[label]["drift"] = weight_drift(path)

    labels = [l for l, _ in pairs]
    keys = ["synth_latent_mse", "synth_psnr", "synth_ssim", "real_psnr", "real_ssim",
            "zT_std_synth", "zT_std_real"]
    print_table("round-trip", labels, {k: [results[l][k] for l in labels] for k in keys})
    print("\n(z_T std: 1.0 = the noise the teacher expects)")

    if not args.no_drift:
        groups = [g for g, _ in GROUPS]
        print_table("drift vs teacher %", labels,
                    {g: [results[l]["drift"][g] for l in labels] for g in groups})
        print("\n(0.000 = frozen; --update_layers ver3 freezes attn1/attn2)")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"\n[osve] wrote {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Train the OSVE single-step inversion encoder on top of a frozen DMD2 teacher.

    z_T     ~ N(0, I)                       (synthetic, no image dataset needed)
    z_0      = G(z_T, c)                    frozen DMD2 one-step teacher
    z_T_hat  = E_theta(z_0, t=999, c)       trainable encoder (SD1.5 UNet init from G)
    z_0_hat  = G(z_T_hat, c)

    L = lambda_recon * ||z_0_hat - z_0||^2
      + lambda_sae   * ||G(z_T_hat, c~) - G(z_T, c~)||^2      (Structure-Aware Editing)

`c~` is `c` with uniform noise on its content tokens. See osve/losses.py.

Paper setting (DMD2 SD1.5, JourneyDB):
    --batch_size 16 -t 999 --update_scheme full_finetune --lr 1e-5
    --loss_recon --loss_sae --token_perturbation_lambda 0.1

Multi-GPU (DDP) -- `--batch_size` is PER RANK, so the global batch is
batch_size * nproc_per_node. Two H200s at --batch_size 8 reproduce the paper's
global batch of 16:

    torchrun --standalone --nproc_per_node=2 train_inversion_encoder.py \
        --batch_size 8 --loss_recon --loss_sae

Reproducing an earlier checkpoint: keep --legacy_prev (the default). The
original script called the sampler with the *strings* "True"/"False", which are
both truthy in Python, so every generator call except the one producing z_0 took
the DDIM-to-t_prev branch. Setting --no-legacy_prev makes all four calls use the
plain x0 branch, which is what the equations say, but it does not match the
released checkpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import optim

sys.path.insert(0, str(Path(__file__).resolve().parent))

from osve import config as C
from osve.data import build_prompt_loader
from osve.losses import perturb_prompt_embeds, recon_loss, sae_loss
from osve.models import load_inversion_encoder, load_teacher_unet
from osve.sampling import encode_prompt, sample


# Which parameters to FREEZE under --update_scheme full_finetune. Substring match
# on parameter names, exactly as the original script did. ver3 freezes all self-
# and cross-attention projections (93.5 M / 859.5 M = 10.9%) and is what the
# shipped 49k encoder was trained with -- see docs/EVALUATION.md.
FREEZE_PATTERNS = {
    "ver1": [],
    "ver2": ["attn2.to_k", "attn2.to_v"],
    "ver3": ["attn"],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)

    # models
    p.add_argument("--base_model", type=str, default=C.SD15_BASE)
    p.add_argument("--teacher_weights", type=str, default=None,
                   help="DMD2 SD1.5 UNet .bin (default: local model store, else HF hub)")
    p.add_argument("--resume", type=str, default=None,
                   help="Encoder checkpoint to continue from (default: init from teacher)")
    p.add_argument("--start_step", type=int, default=0,
                   help="Completed optimizer steps in a weights-only --resume checkpoint. "
                        "Keeps cumulative checkpoint numbering; optimizer starts fresh. "
                        "--iter remains the total target number of micro-iterations.")
    p.add_argument("--resume_state", type=str, default=None,
                   help="state.pt from an interrupted run: restores the optimizer "
                        "moments and step counter too, and loads the weights it "
                        "points at unless --resume overrides them.")

    # data
    p.add_argument("--dataset", choices=["journeyDB", "laion", "custom"], default="journeyDB")
    p.add_argument("--prompt_file", type=str, default=None)
    p.add_argument("--dataset_length", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=4)

    # optimisation
    p.add_argument("--iter", type=int, default=100000)
    p.add_argument("--batch_size", type=int, default=16,
                   help="PER RANK under torchrun; global batch = batch_size * world_size")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--optimizer_type", choices=["adam", "adamw"], default="adamw")
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--grad_norm", type=float, default=0.0, help="0 disables clipping")
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=0)

    # encoder
    p.add_argument("-t", "--timestep", type=int, default=C.ENCODER_TIMESTEP,
                   help="Timestep fed to the encoder. -1 samples uniformly each step.")
    p.add_argument("--update_scheme", choices=["full_finetune", "lora"], default="full_finetune")
    p.add_argument("--update_layers", choices=list(FREEZE_PATTERNS), default="ver3",
                   help="Which parameters to FREEZE during full finetuning. "
                        "ver3 (freeze attention projections) is what the shipped "
                        "49k encoder used; ver1 trains everything.")
    p.add_argument("--lora_rank", type=int, default=64)
    p.add_argument("--init_lora_weights", type=str, default="gaussian")

    # losses
    p.add_argument("--loss_recon", action="store_true", default=True)
    p.add_argument("--no-loss_recon", dest="loss_recon", action="store_false")
    p.add_argument("--loss_recon_lambda", type=float, default=1.0)
    p.add_argument("--loss_sae", action="store_true",
                   help="Structure-Aware Editing loss (paper default: on)")
    p.add_argument("--loss_sae_lambda", type=float, default=1.0)
    p.add_argument("--token_perturbation_lambda", type=float, default=0.1)
    p.add_argument("--legacy_prev", action="store_true", default=True,
                   help="Reproduce the original prev=step_prev behaviour (default)")
    p.add_argument("--no-legacy_prev", dest="legacy_prev", action="store_false")

    # io
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--exp", type=str, default=None)
    p.add_argument("--print_freq", type=int, default=100)
    p.add_argument("--save_freq", type=int, default=1000)
    p.add_argument("--img_freq", type=int, default=1000)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="OSVE")
    p.add_argument("--device", type=str, default="cuda:0")

    args = p.parse_args()
    if args.start_step < 0:
        p.error("--start_step must be nonnegative")
    if args.start_step and (not args.resume or args.resume_state):
        p.error("--start_step requires --resume and cannot be combined with --resume_state")
    if args.gradient_accumulation_steps < 1:
        p.error("--gradient_accumulation_steps must be positive")
    if args.iter <= args.start_step * args.gradient_accumulation_steps:
        p.error("--iter must exceed the completed micro-iterations at --start_step")
    return args


def setup_distributed(args):
    """Initialise DDP from torchrun's env vars. Returns (rank, world_size, local_rank)."""
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size <= 1:
        return 0, 1, 0

    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")
    args.device = f"cuda:{local_rank}"
    return rank, world_size, local_rank


def build_exp_name(args) -> str:
    parts = ["DMD2", args.dataset, f"B{args.batch_size}", f"t{args.timestep}",
             args.update_scheme, args.update_layers]
    if args.loss_recon:
        parts.append("recon")
    if args.loss_sae:
        parts.append(f"sae{args.token_perturbation_lambda}")
    parts.append(f"lr{args.lr}")
    return "_".join(parts)


def resolve_prompt_file(args) -> Path:
    if args.prompt_file:
        return Path(args.prompt_file)
    if args.dataset == "journeyDB":
        return C.JOURNEYDB_PROMPTS
    if args.dataset == "laion":
        return C.LAION_PROMPTS
    raise ValueError("--dataset custom requires --prompt_file")


def main() -> None:
    args = parse_args()
    rank, world_size, local_rank = setup_distributed(args)
    is_main = rank == 0

    args.exp = args.exp or build_exp_name(args)
    out_dir = Path(args.output_dir or (C.OSVE_ROOT / "outputs" / args.exp))
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = dict(vars(args), world_size=world_size,
                    global_batch_size=args.batch_size * world_size)
        (out_dir / "args.json").write_text(json.dumps(meta, indent=2, default=str))
        print(f"[osve] experiment: {args.exp}\n[osve] output: {out_dir}")
        print(f"[osve] world_size={world_size}, per-rank batch={args.batch_size}, "
              f"global batch={args.batch_size * world_size}")

    # Different noise per rank, or both GPUs would train on identical z_T.
    seed = args.seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    # ------------------------------------------------------------- models
    from diffusers import AutoencoderKL, LCMScheduler
    from transformers import CLIPTextModel, CLIPTokenizer

    train_state = None
    if args.resume_state:
        train_state = torch.load(args.resume_state, map_location="cpu")
        if args.resume is None:
            args.resume = train_state["weights"]
        if is_main:
            print(f"[osve] resuming from step {train_state['global_step']} "
                  f"(weights {args.resume})")

    teacher = load_teacher_unet(device, dtype, args.base_model, args.teacher_weights)
    teacher.eval().requires_grad_(False)

    encoder = load_inversion_encoder(device, dtype, ckpt=args.resume,
                                     base_model=args.base_model, init_from_teacher=teacher)
    encoder.train()

    vae = AutoencoderKL.from_pretrained(args.base_model, subfolder="vae").to(
        device, dtype=torch.float32).eval().requires_grad_(False)
    tokenizer = CLIPTokenizer.from_pretrained(args.base_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.base_model, subfolder="text_encoder").to(
        device, dtype=dtype).eval().requires_grad_(False)
    scheduler = LCMScheduler.from_pretrained(args.base_model, subfolder="scheduler")

    if args.update_scheme == "lora":
        from peft import LoraConfig
        target_modules = [
            "conv_in", "conv_out", "time_embedding.linear_1", "time_embedding.linear_2",
            "time_emb_proj", "conv1", "conv2", "conv_shortcut",
            "attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0",
            "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0",
        ]
        encoder.add_adapter(LoraConfig(r=args.lora_rank, lora_alpha=args.lora_rank,
                                       init_lora_weights=args.init_lora_weights,
                                       target_modules=target_modules), adapter_name="lora")
        encoder.set_adapter("lora")
        for name, param in encoder.named_parameters():
            param.requires_grad = "lora" in name
    else:
        encoder.requires_grad_(True)
        frozen_patterns = FREEZE_PATTERNS[args.update_layers]
        if frozen_patterns:
            frozen = 0
            for name, param in encoder.named_parameters():
                if any(pat.lower() in name.lower() for pat in frozen_patterns):
                    param.requires_grad = False
                    frozen += param.numel()
            if is_main:
                print(f"[osve] update_layers={args.update_layers}: froze {frozen:,} "
                      f"parameters matching {frozen_patterns}")

    if args.gradient_checkpointing:
        encoder.enable_gradient_checkpointing()

    trainable = [p for p in encoder.parameters() if p.requires_grad]
    if is_main:
        print(f"[osve] trainable parameters: {sum(p.numel() for p in trainable):,}")

    opt_cls = optim.AdamW if args.optimizer_type == "adamw" else optim.Adam
    optimizer = opt_cls(trainable, lr=args.lr, betas=(0.9, 0.999), eps=1e-8,
                        weight_decay=args.weight_decay)

    # `encoder` becomes the DDP wrapper; `encoder_module` stays the raw UNet for
    # saving and previews.
    encoder_module = encoder
    if world_size > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        encoder = DDP(encoder, device_ids=[local_rank], output_device=local_rank,
                      # gradient checkpointing reuses the graph; DDP needs to be told
                      static_graph=bool(args.gradient_checkpointing))

    # --------------------------------------------------------------- data
    prompt_loader = build_prompt_loader(resolve_prompt_file(args), args.batch_size,
                                        length=args.dataset_length,
                                        num_workers=args.num_workers,
                                        world_size=world_size, rank=rank, seed=args.seed)

    run = None
    if args.wandb and is_main:
        import wandb
        run = wandb.init(project=args.wandb_project, name=args.exp, config=vars(args))

    # In the original code the sampler received the strings "True"/"False"; both
    # are truthy, so these three calls all used the step_prev branch.
    prev_recon = bool(args.legacy_prev)
    prev_edit = bool(args.legacy_prev)

    latent_hw = C.LATENT_SIZE
    accum = args.gradient_accumulation_steps
    optimizer.zero_grad(set_to_none=True)
    global_step = args.start_step
    start_iter = args.start_step * accum
    if train_state is not None:
        optimizer.load_state_dict(train_state["optimizer"])
        global_step = train_state["global_step"]
        start_iter = train_state["iter"]
        del train_state
    elif args.resume and is_main:
        print(f"[osve] weights-only continuation from step {global_step}: {args.resume}; "
              "optimizer moments and data/RNG stream start fresh", flush=True)
    initial_global_step = global_step
    start = datetime.now()

    def gen(latents, embeds, prev):
        return sample(unet=teacher, tokenizer=tokenizer, text_encoder=text_encoder,
                      scheduler=scheduler, vae=vae, latents=latents, prompt_embeds=embeds,
                      guidance_scale=1.0, return_type="pt", prev=prev)

    for i in range(start_iter, args.iter):
        prompts = next(prompt_loader)
        prompt_embeds, _ = encode_prompt(tokenizer=tokenizer, text_encoder=text_encoder,
                                         prompt=list(prompts), do_classifier_free_guidance=False,
                                         device=device)

        z_T = torch.randn(len(prompts), C.LATENT_CHANNELS, latent_hw, latent_hw,
                          device=device, dtype=dtype)

        # ---- aligned pair from the frozen teacher (no gradient) ----
        with torch.no_grad():
            z_0 = gen(z_T, prompt_embeds, prev=False)

        # ---- single-step inversion ----
        t = random.randint(0, 999) if args.timestep == -1 else args.timestep
        z_T_hat = encoder(z_0, t, encoder_hidden_states=prompt_embeds)[0]

        # ---- reconstruction branch ----
        loss_r = torch.zeros((), device=device)
        if args.loss_recon:
            z_0_hat = gen(z_T_hat, prompt_embeds, prev=prev_recon)
            loss_r = recon_loss(z_0_hat, z_0)

        # ---- SAE branch ----
        loss_s = torch.zeros((), device=device)
        if args.loss_sae:
            embeds_edit = perturb_prompt_embeds(prompt_embeds, list(prompts), tokenizer,
                                                args.token_perturbation_lambda)
            with torch.no_grad():
                z_0_edit = gen(z_T, embeds_edit, prev=prev_edit)
            z_0_hat_edit = gen(z_T_hat, embeds_edit, prev=prev_edit)
            loss_s = sae_loss(z_0_hat_edit, z_0_edit)

        loss = args.loss_recon_lambda * loss_r + args.loss_sae_lambda * loss_s
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Non-finite loss at iteration {i}; stopping before update")

        at_boundary = (i + 1) % accum == 0 or i == args.iter - 1
        if world_size > 1 and not at_boundary:
            with encoder.no_sync():          # skip the all-reduce on micro-steps
                (loss / accum).backward()
        else:
            (loss / accum).backward()

        if at_boundary:
            if args.grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(trainable, args.grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            print_step = (global_step == initial_global_step + 1
                          or global_step % args.print_freq == 0)
            need_log = (run is not None) or print_step
            if need_log:
                stats = torch.stack([loss.detach(), loss_r.detach(), loss_s.detach()]).float()
                if world_size > 1:
                    import torch.distributed as dist
                    dist.all_reduce(stats, op=dist.ReduceOp.AVG)
                l_tot, l_rec, l_sae = stats.tolist()

            if run is not None:
                run.log({"iteration": i, "global_step": global_step,
                         "loss_total": l_tot, "loss_recon": l_rec, "loss_sae": l_sae})

            if is_main and print_step:
                elapsed = datetime.now() - start
                done = i - start_iter + 1          # this process's own progress
                eta = elapsed / done * (args.iter - i - 1)
                print(f"[step {global_step}] iter {i}/{args.iter} "
                      f"loss {l_tot:.4f} (recon {l_rec:.4f} sae {l_sae:.4f}) "
                      f"| {elapsed} elapsed, ETA {eta}", flush=True)

            if is_main and global_step % args.save_freq == 0:
                ckpt = out_dir / f"{global_step:06d}_unet.pt"
                ckpt_tmp = ckpt.with_suffix(".pt.tmp")
                torch.save(encoder_module.state_dict(), ckpt_tmp)
                ckpt_tmp.replace(ckpt)
                # Separate rolling training state so an interrupted long run can
                # resume without losing the Adam moments. Written to a temp file
                # first: a partial state.pt would break resume entirely.
                tmp = out_dir / "state.pt.tmp"
                torch.save({"optimizer": optimizer.state_dict(),
                            "global_step": global_step, "iter": i + 1,
                            "weights": str(ckpt)}, tmp)
                tmp.replace(out_dir / "state.pt")
                print(f"[osve] saved {ckpt} (+ state.pt)", flush=True)

            if is_main and args.img_freq and global_step % args.img_freq == 0:
                _save_preview(encoder_module, teacher, tokenizer, text_encoder, scheduler,
                              vae, device, dtype, args, out_dir, global_step)

    if is_main:
        torch.save(encoder_module.state_dict(), out_dir / "final_unet.pt")
        print(f"[osve] done -> {out_dir/'final_unet.pt'}", flush=True)

    if world_size > 1:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()


@torch.no_grad()
def _save_preview(encoder, teacher, tokenizer, text_encoder, scheduler, vae,
                  device, dtype, args, out_dir: Path, step: int) -> None:
    """Round-trip a few fixed prompts so training progress is visible."""
    from torchvision.utils import save_image

    prompts = ["a photo of a dog", "a photo of a cat",
               "a red sports car on a street", "a painting of a castle"]
    encoder.eval()
    try:
        embeds, _ = encode_prompt(tokenizer=tokenizer, text_encoder=text_encoder,
                                  prompt=prompts, do_classifier_free_guidance=False,
                                  device=device)
        z_T = torch.randn(len(prompts), C.LATENT_CHANNELS, C.LATENT_SIZE, C.LATENT_SIZE,
                          device=device, dtype=dtype)
        z_0 = sample(teacher, tokenizer, text_encoder, scheduler, vae, z_T,
                     prompt_embeds=embeds, guidance_scale=1.0, return_type="pt", prev=False)
        z_T_hat = encoder(z_0, args.timestep if args.timestep != -1 else 999,
                          encoder_hidden_states=embeds)[0]
        z_0_hat = sample(teacher, tokenizer, text_encoder, scheduler, vae, z_T_hat,
                         prompt_embeds=embeds, guidance_scale=1.0, return_type="pt",
                         prev=bool(args.legacy_prev))
        imgs = torch.cat([
            vae.decode(z_0.float() / vae.config.scaling_factor, return_dict=False)[0],
            vae.decode(z_0_hat.float() / vae.config.scaling_factor, return_dict=False)[0],
        ], dim=0)
        preview_dir = out_dir / "previews"
        preview_dir.mkdir(exist_ok=True)
        save_image((imgs / 2 + 0.5).clamp(0, 1), preview_dir / f"{step:06d}.png",
                   nrow=len(prompts))
    except Exception as exc:                                   # previews are best-effort
        print(f"[osve] preview failed at step {step}: {exc}")
    finally:
        encoder.train()


if __name__ == "__main__":
    main()

"""
Training script for Residual Diffusion UNet (Stage 2).

Usage:
    python scripts/train.py --config configs/default.yaml

Assumes HAT caching has already been completed (see scripts/cache_hat.py).
"""

import argparse
import copy
import os
import sys
import time
from typing import cast

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.dataset import ResidualDiffusionDataset
from models.diffusion import GaussianDiffusion
from models.unet import UNet
from models.yoda import yoda_ddim_sample

if not hasattr(torch, "cuda") or not hasattr(torch.cuda, "amp"):
    class _NoopAutocast:
        def __init__(self, enabled=True):
            self.enabled = enabled

        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    class _NoopGradScaler:
        def __init__(self, enabled=True):
            self._enabled = enabled

        def scale(self, loss):
            return loss

        def unscale_(self, optimizer):
            return None

        def step(self, optimizer):
            return optimizer.step()

        def update(self):
            return None

        def state_dict(self):
            return {}

        def load_state_dict(self, state_dict):
            return None

    autocast = _NoopAutocast
    GradScaler = _NoopGradScaler
else:
    GradScaler = torch.cuda.amp.GradScaler
    autocast = torch.cuda.amp.autocast

from torch.nn.utils.clip_grad import clip_grad_norm_


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--resume", default=None, help="Checkpoint path to resume from")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Training device (auto: cuda if available, else cpu)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            print("WARNING: cuda requested but not available. Falling back to cpu.")
            device = torch.device("cpu")
        else:
            device = torch.device(args.device)

    if device.type == "cpu" and cfg["training"].get("fp16", False):
        print("WARNING: fp16 is enabled but device is cpu. Forcing fp16=False.")
        cfg["training"]["fp16"] = False

    # ── Directories ────────────────────────────────────────────────────
    out_dir = cfg["logging"]["output_dir"]
    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)

    # ── Model ──────────────────────────────────────────────────────────
    unet = UNet(
        in_ch=6,
        out_ch=3,
        t_emb_dim=cfg["model"]["t_emb_dim"],
        dropout=cfg["model"]["dropout"],
        use_checkpoint=cfg["model"]["use_checkpoint"],
    ).to(device)

    ema_model = copy.deepcopy(unet)
    ema_model.requires_grad_(False)

    param_count = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    print(f"UNet parameters: {param_count / 1e6:.2f}M")

    # ── Diffusion ──────────────────────────────────────────────────────
    diffusion = GaussianDiffusion(
        T=cfg["model"]["T"],
        beta_start=cfg["model"]["beta_start"],
        beta_end=cfg["model"]["beta_end"],
    ).to(device)

    # ── Optimizer & Scaler ─────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        unet.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
        betas=tuple(cfg["training"]["betas"]),
    )
    scaler = GradScaler(enabled=cfg["training"]["fp16"])

    # ── Dataset / Loader ───────────────────────────────────────────────
    data_root = cfg["data"]["data_root"]
    train_dataset = ResidualDiffusionDataset(
        hr_dir=os.path.join(data_root, "train", "hr"),
        hat_cache_dir=os.path.join(data_root, "train", "hat_cache"),
        patch_size=cfg["data"]["patch_size"],
        augment=cfg["data"]["augment"],
    )
    batch_size = cfg["training"]["batch_size"]
    if batch_size > len(train_dataset):
        print(
            f"WARNING: batch_size ({batch_size}) > dataset size ({len(train_dataset)}). "
            f"Falling back to batch_size={len(train_dataset)} for this run."
        )
        batch_size = max(1, len(train_dataset))

    num_workers = cfg["data"]["num_workers"]
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(num_workers > 0),
    )
    loader_iter = infinite_loader(train_loader)
    print(f"Training set: {len(train_dataset)} images")

    # ── Resume ─────────────────────────────────────────────────────────
    start_step = 0
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        unet.load_state_dict(ckpt["unet"])
        ema_model.load_state_dict(ckpt["ema_model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step = ckpt["step"] + 1
        print(f"Resumed from step {start_step}")

    # ── Training ───────────────────────────────────────────────────────
    total_steps = cfg["training"]["total_steps"]
    warmup_steps = cfg["training"]["warmup_steps"]
    grad_clip = cfg["training"]["grad_clip"]
    ema_decay = cfg["training"]["ema_decay"]
    log_every = cfg["logging"]["log_every"]
    save_every = cfg["logging"]["save_every"]
    sample_every = cfg["logging"]["sample_every"]
    T = cfg["model"]["T"]

    log_path = os.path.join(out_dir, "logs", "train.log")
    log_file = open(log_path, "a")

    unet.train()
    t0 = time.time()

    for step in range(start_step, total_steps):
        batch = cast(dict[str, torch.Tensor], next(loader_iter))
        residual = batch["residual"].to(device)   # (B, 3, 192, 192)
        i_hat = batch["i_hat"].to(device)          # (B, 3, 192, 192)

        # Random timestep
        t = torch.randint(0, T, (residual.shape[0],), device=device)

        # Forward diffusion + loss
        noise = torch.randn_like(residual)
        r_t = diffusion.q_sample(residual, t, noise)

        with autocast(enabled=cfg["training"]["fp16"]):
            unet_input = torch.cat([r_t, i_hat], dim=1)
            noise_pred = unet(unet_input, t)
            loss = F.mse_loss(noise_pred, noise)

        # Backward
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        clip_grad_norm_(unet.parameters(), max_norm=grad_clip)
        scaler.step(optimizer)
        scaler.update()

        # EMA
        with torch.no_grad():
            for p_ema, p in zip(ema_model.parameters(), unet.parameters()):
                p_ema.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)

        # Warmup LR
        if step < warmup_steps:
            lr = cfg["training"]["lr"] * (step + 1) / warmup_steps
            for pg in optimizer.param_groups:
                pg["lr"] = lr

        # ── Logging ────────────────────────────────────────────────────
        if step % log_every == 0:
            elapsed = time.time() - t0
            msg = (
                f"step={step:>7d}  loss={loss.item():.6f}  "
                f"lr={optimizer.param_groups[0]['lr']:.2e}  "
                f"time={elapsed:.1f}s"
            )
            print(msg)
            log_file.write(msg + "\n")
            log_file.flush()

        # ── Save Checkpoint ────────────────────────────────────────────
        if step > 0 and step % save_every == 0:
            ckpt_path = os.path.join(out_dir, "checkpoints", f"step_{step:07d}.pt")
            torch.save(
                {
                    "step": step,
                    "unet": unet.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                },
                ckpt_path,
            )
            print(f"  → saved {ckpt_path}")

        # ── Sample ─────────────────────────────────────────────────────
        if step > 0 and step % sample_every == 0:
            _generate_samples(
                ema_model, diffusion, i_hat[:1], step, out_dir, device
            )

    log_file.close()
    print("Training complete.")


@torch.no_grad()
def _generate_samples(ema_model, diffusion, i_hat_sample, step, out_dir, device):
    ema_model.eval()
    B = i_hat_sample.shape[0]
    shape = (B, 3, i_hat_sample.shape[2], i_hat_sample.shape[3])

    sr = yoda_ddim_sample(
        unet=ema_model,
        diffusion=diffusion,
        i_hat=i_hat_sample,
        shape=shape,
        device=device,
        ddim_steps=50,
        eta=0.0,
    )

    # Save as grid: [HAT | SR]
    import numpy as np
    from PIL import Image

    hat_np = i_hat_sample[0].clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
    sr_np = sr[0].clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
    grid = np.concatenate([hat_np, sr_np], axis=1)
    grid = (grid * 255).round().astype(np.uint8)

    path = os.path.join(out_dir, "samples", f"sample_{step:07d}.png")
    Image.fromarray(grid).save(path)
    print(f"  → sample {path}")

    ema_model.train()


if __name__ == "__main__":
    main()

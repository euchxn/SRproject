"""
Full inference pipeline: LR → HAT → Residual Diffusion → SR.

Usage:
    python scripts/inference.py \
        --input   path/to/lr_image.png \
        --output  path/to/sr_output.png \
        --unet_ckpt outputs/checkpoints/step_0500000.pt \
        --config  configs/default.yaml
"""

import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import yaml

from models.diffusion import GaussianDiffusion
from models.unet import UNet
from models.yoda import tiled_yoda_diffusion
from scripts.cache_hat import build_hat_model, sliding_window_inference


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


@torch.no_grad()
def inference(lr_image, hat_model, unet, diffusion, cfg, device):
    """
    Full two-stage SR pipeline.

    Parameters
    ----------
    lr_image  : (1, 3, H, W) LR tensor in [0, 1]
    hat_model : pretrained HAT-S
    unet      : trained residual diffusion UNet (EMA)
    diffusion : GaussianDiffusion instance
    cfg       : config dict

    Returns
    -------
    sr : (1, 3, H*4, W*4) final SR tensor in [0, 1]
    """
    # Stage 1: HAT
    i_hat = sliding_window_inference(
        model=hat_model,
        image=lr_image,
        tile_size=cfg["hat"]["tile_size"],
        tile_overlap=cfg["hat"]["tile_overlap"],
        scale=cfg["hat"]["scale"],
    )

    # Stage 2: tiled YODA diffusion
    sr = tiled_yoda_diffusion(
        unet=unet,
        diffusion=diffusion,
        i_hat=i_hat,
        tile_size=cfg["inference"]["tile_size"],
        tile_overlap=cfg["inference"]["tile_overlap"],
        ddim_steps=cfg["inference"]["ddim_steps"],
        eta=cfg["inference"]["eta"],
        device=device,
    )

    return sr


def main():
    parser = argparse.ArgumentParser(description="HAT-YODA Residual Diffusion Inference")
    parser.add_argument("--input", required=True, help="Path to LR image or directory")
    parser.add_argument("--output", required=True, help="Output path (file or directory)")
    parser.add_argument("--unet_ckpt", required=True, help="UNet checkpoint (.pt)")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ── Load models ────────────────────────────────────────────────────
    print("Loading HAT-S ...")
    hat_model = build_hat_model(cfg["hat"]["checkpoint"], device)

    print("Loading UNet ...")
    unet = UNet(
        in_ch=6,
        out_ch=3,
        t_emb_dim=cfg["model"]["t_emb_dim"],
        dropout=0.0,
        use_checkpoint=False,
    ).to(device)

    ckpt = torch.load(args.unet_ckpt, map_location=device)
    unet.load_state_dict(ckpt["ema_model"])
    unet.eval()

    diffusion = GaussianDiffusion(
        T=cfg["model"]["T"],
        beta_start=cfg["model"]["beta_start"],
        beta_end=cfg["model"]["beta_end"],
    ).to(device)

    # ── Process ────────────────────────────────────────────────────────
    if os.path.isdir(args.input):
        exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
        files = sorted(
            f for f in os.listdir(args.input)
            if os.path.splitext(f)[1].lower() in exts
        )
        os.makedirs(args.output, exist_ok=True)

        for fname in files:
            in_path = os.path.join(args.input, fname)
            out_path = os.path.join(args.output, os.path.splitext(fname)[0] + ".png")
            _process_single(in_path, out_path, hat_model, unet, diffusion, cfg, device)
    else:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        _process_single(args.input, args.output, hat_model, unet, diffusion, cfg, device)


def _process_single(in_path, out_path, hat_model, unet, diffusion, cfg, device):
    print(f"Processing {in_path} ...")
    img = Image.open(in_path).convert("RGB")
    img_np = np.array(img, dtype=np.float32) / 255.0
    lr_tensor = (
        torch.from_numpy(np.transpose(img_np, (2, 0, 1)))
        .unsqueeze(0)
        .to(device)
    )

    sr = inference(lr_tensor, hat_model, unet, diffusion, cfg, device)

    sr_np = sr.squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
    sr_np = (sr_np * 255.0).round().astype(np.uint8)
    Image.fromarray(sr_np).save(out_path)
    print(f"  → {out_path}")


if __name__ == "__main__":
    main()

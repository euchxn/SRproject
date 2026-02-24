import argparse
import os
import shutil
import tempfile

import numpy as np
import torch
from PIL import Image

import yaml

import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.dataset import ResidualDiffusionDataset
from models.diffusion import GaussianDiffusion
from models.unet import UNet
from models.yoda import yoda_ddim_sample


def make_dummy_image(path, size):
    arr = (np.random.RandomState(0).rand(size, size, 3) * 255.0).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def smoke_dataset(tmp_dir, patch_size=192):
    hr_dir = os.path.join(tmp_dir, "hr")
    hat_dir = os.path.join(tmp_dir, "hat")
    os.makedirs(hr_dir, exist_ok=True)
    os.makedirs(hat_dir, exist_ok=True)

    for idx in range(2):
        make_dummy_image(os.path.join(hr_dir, f"img_{idx}.png"), patch_size)
        make_dummy_image(os.path.join(hat_dir, f"img_{idx}.png"), patch_size)

    dataset = ResidualDiffusionDataset(
        hr_dir=hr_dir,
        hat_cache_dir=hat_dir,
        patch_size=patch_size,
        augment=False,
    )
    sample = dataset[0]

    print("[smoke] dataset keys:", sorted(sample.keys()))
    print("[smoke] residual shape:", tuple(sample["residual"].shape))
    print("[smoke] i_hat shape:", tuple(sample["i_hat"].shape))


def smoke_unet_diffusion(device, size, ddim_steps):
    unet = UNet(in_ch=6, out_ch=3, t_emb_dim=512, dropout=0.0, use_checkpoint=False).to(
        device
    )
    diffusion = GaussianDiffusion(T=8, beta_start=1e-4, beta_end=0.02).to(device)

    residual = torch.randn(1, 3, size, size, device=device)
    i_hat = torch.randn(1, 3, size, size, device=device)
    t = torch.randint(0, diffusion.T, (1,), device=device)
    noise = torch.randn_like(residual)

    r_t = diffusion.q_sample(residual, t, noise)
    noise_pred = unet(torch.cat([r_t, i_hat], dim=1), t)
    loss = torch.nn.functional.mse_loss(noise_pred, noise)
    print("[smoke] q_sample shape:", tuple(r_t.shape))
    print(f"[smoke] p_losses(mse proxy): {loss.item():.6f}")

    out = yoda_ddim_sample(
        unet=unet,
        diffusion=diffusion,
        i_hat=i_hat,
        shape=residual.shape,
        device=device,
        ddim_steps=ddim_steps,
        eta=0.0,
    )
    print("[smoke] yoda_ddim output shape:", tuple(out.shape))


def smoke_read_config():
    cfg_path = os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    print("[smoke] config loaded: T=", cfg["model"]["T"], "/ total_steps=", cfg["training"]["total_steps"])


def main():
    parser = argparse.ArgumentParser(description="SRmodel smoke test")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[smoke] using device: {device}")

    tmp_dir = tempfile.mkdtemp(prefix="srmodel_smoke_")
    try:
        smoke_read_config()
        patch_size = max(192, ((args.size + 15) // 16) * 16)
        smoke_dataset(tmp_dir, patch_size=patch_size)
        smoke_unet_diffusion(device, size=args.size, ddim_steps=args.steps)
        print("[smoke] completed")
    finally:
        shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    main()

"""
HAT-S x4 caching script — run once before training.

Reads all LR images, runs HAT sliding-window inference, and saves
the SR outputs to ``hat_cache/`` directories.

Usage:
    python scripts/cache_hat.py \
        --lr_dir  datasets/train/lr \
        --out_dir datasets/train/hat_cache \
        --ckpt    pretrained/HAT-S_SRx4.pth \
        --tile_size 128 --tile_overlap 16 --scale 4
"""

import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


def load_image_tensor(path, device):
    img = Image.open(path).convert("RGB")
    img = np.array(img, dtype=np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    return torch.from_numpy(img).unsqueeze(0).to(device)


def save_image_tensor(tensor, path):
    img = tensor.squeeze(0).clamp(0, 1).cpu().numpy()
    img = np.transpose(img, (1, 2, 0))
    img = (img * 255.0).round().astype(np.uint8)
    Image.fromarray(img).save(path)


def sliding_window_inference(model, image, tile_size=128, tile_overlap=16, scale=4):
    """
    Tile-based HAT inference with overlap blending.

    Parameters
    ----------
    model       : HAT model (eval mode, no_grad)
    image       : (1, 3, H, W) LR image tensor
    tile_size   : int, LR-space tile side
    tile_overlap: int, overlap between adjacent tiles
    scale       : int, upscale factor

    Returns
    -------
    (1, 3, H*scale, W*scale) SR tensor
    """
    B, C, H, W = image.shape
    stride = tile_size - tile_overlap
    out_h, out_w = H * scale, W * scale

    output = torch.zeros(B, C, out_h, out_w, device=image.device)
    weight = torch.zeros(B, 1, out_h, out_w, device=image.device)

    for y in range(0, H, stride):
        for x in range(0, W, stride):
            y_end = min(y + tile_size, H)
            x_end = min(x + tile_size, W)
            y_start = y_end - tile_size
            x_start = x_end - tile_size

            tile = image[:, :, y_start:y_end, x_start:x_end]

            with torch.no_grad():
                sr_tile = model(tile)

            oy, ox = y_start * scale, x_start * scale
            oh, ow = sr_tile.shape[2], sr_tile.shape[3]
            output[:, :, oy : oy + oh, ox : ox + ow] += sr_tile
            weight[:, :, oy : oy + oh, ox : ox + ow] += 1.0

    return output / weight


def build_hat_model(ckpt_path, device):
    """
    Build HAT-S model and load pretrained weights.

    Requires the ``hat`` package from https://github.com/XPixelGroup/HAT.
    Install: pip install -e . (from cloned HAT repo)
    """
    try:
        from hat.archs.hat_arch import HAT
    except ImportError:
        print(
            "ERROR: Cannot import HAT. Please install from "
            "https://github.com/XPixelGroup/HAT\n"
            "  git clone https://github.com/XPixelGroup/HAT && cd HAT && pip install -e ."
        )
        sys.exit(1)

    model = HAT(
        img_size=64,
        patch_size=1,
        in_chans=3,
        embed_dim=144,
        depths=[6, 6, 6, 6, 6, 6],
        num_heads=[6, 6, 6, 6, 6, 6],
        window_size=16,
        compress_ratio=3,
        squeeze_factor=30,
        conv_scale=0.01,
        overlap_ratio=0.5,
        mlp_ratio=2,
        upscale=4,
        img_range=1.0,
        upsampler="pixelshuffle",
        resi_connection="1conv",
    )

    state = torch.load(ckpt_path, map_location="cpu")
    if "params_ema" in state:
        state = state["params_ema"]
    elif "params" in state:
        state = state["params"]

    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    model.requires_grad_(False)
    return model


def main():
    parser = argparse.ArgumentParser(description="Cache HAT-S x4 outputs")
    parser.add_argument("--lr_dir", required=True, help="Directory of LR images")
    parser.add_argument("--out_dir", required=True, help="Output directory for cached SR")
    parser.add_argument("--ckpt", default="pretrained/HAT-S_SRx4.pth")
    parser.add_argument("--tile_size", type=int, default=128)
    parser.add_argument("--tile_overlap", type=int, default=16)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print(f"Loading HAT-S from {args.ckpt} ...")
    model = build_hat_model(args.ckpt, device)

    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    lr_files = sorted(
        f for f in os.listdir(args.lr_dir)
        if os.path.splitext(f)[1].lower() in exts
    )
    print(f"Found {len(lr_files)} LR images in {args.lr_dir}")

    for fname in tqdm(lr_files, desc="HAT caching"):
        lr_path = os.path.join(args.lr_dir, fname)
        lr_tensor = load_image_tensor(lr_path, device)

        sr_tensor = sliding_window_inference(
            model, lr_tensor,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
            scale=args.scale,
        )

        out_name = os.path.splitext(fname)[0] + ".png"
        out_path = os.path.join(args.out_dir, out_name)
        save_image_tensor(sr_tensor, out_path)

    print(f"Done. Cached {len(lr_files)} images → {args.out_dir}")


if __name__ == "__main__":
    main()

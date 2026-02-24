"""
Evaluation script — compute distortion & perceptual metrics.

Usage:
    python scripts/evaluate.py \
        --sr_dir  outputs/sr_results/ \
        --hr_dir  datasets/test/hr/ \
        --hat_dir datasets/test/hat_cache/

Metrics:
    Distortion  : PSNR, SSIM
    Perceptual  : LPIPS (optional, requires ``pip install lpips``)
"""

import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def load_image_np(path):
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.float64) / 255.0


def compute_psnr(img1, img2, max_val=1.0):
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10(max_val ** 2 / mse)


def compute_ssim(img1, img2):
    """SSIM via skimage (if available), else simple PSNR-only fallback."""
    try:
        from skimage.metrics import structural_similarity
        return structural_similarity(
            img1, img2, multichannel=True, channel_axis=-1, data_range=1.0,
        )
    except ImportError:
        print("WARNING: skimage not installed — SSIM will be reported as N/A")
        return None


def compute_lpips(sr_dir, hr_dir, file_pairs, device="cuda"):
    """LPIPS via the ``lpips`` package (optional)."""
    try:
        import lpips
        import torch
    except ImportError:
        print("WARNING: lpips/torch not installed — LPIPS will be skipped")
        return None

    loss_fn = lpips.LPIPS(net="alex").to(device)
    scores = []

    for sr_name, hr_name in file_pairs:
        sr_img = _to_tensor(os.path.join(sr_dir, sr_name)).to(device)
        hr_img = _to_tensor(os.path.join(hr_dir, hr_name)).to(device)
        with torch.no_grad():
            score = loss_fn(sr_img, hr_img).item()
        scores.append(score)

    return np.mean(scores)


def _to_tensor(path):
    import torch
    img = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    return torch.from_numpy(img).unsqueeze(0) * 2.0 - 1.0  # [-1, 1]




def compute_fid(sr_dir, hr_dir):
    """FID via ``torch_fidelity`` (optional, dataset-level metric)."""
    try:
        from torch_fidelity import calculate_metrics
    except ImportError:
        print("WARNING: torch_fidelity not installed — FID will be skipped")
        return None

    metrics = calculate_metrics(
        input1=sr_dir,
        input2=hr_dir,
        cuda=True,
        fid=True,
        isc=False,
        kid=False,
        verbose=False,
    )
    return metrics.get("frechet_inception_distance", None)

def main():
    parser = argparse.ArgumentParser(description="Evaluate SR metrics")
    parser.add_argument("--sr_dir", required=True, help="Directory with SR results")
    parser.add_argument("--hr_dir", required=True, help="Directory with HR ground truth")
    parser.add_argument("--hat_dir", default=None, help="HAT cache dir (for HAT-only baseline)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no_fid", action="store_true", help="Skip FID computation")
    args = parser.parse_args()

    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

    sr_files = sorted(
        f for f in os.listdir(args.sr_dir)
        if os.path.splitext(f)[1].lower() in exts
    )
    hr_files = sorted(
        f for f in os.listdir(args.hr_dir)
        if os.path.splitext(f)[1].lower() in exts
    )

    assert len(sr_files) == len(hr_files), (
        f"SR ({len(sr_files)}) and HR ({len(hr_files)}) image counts differ"
    )

    # ── Distortion metrics ─────────────────────────────────────────────
    psnr_vals, ssim_vals = [], []
    hat_psnr_vals, hat_ssim_vals = [], []

    for sr_name, hr_name in zip(sr_files, hr_files):
        hr_img = load_image_np(os.path.join(args.hr_dir, hr_name))
        sr_img = load_image_np(os.path.join(args.sr_dir, sr_name))

        psnr_vals.append(compute_psnr(sr_img, hr_img))
        ssim_val = compute_ssim(sr_img, hr_img)
        if ssim_val is not None:
            ssim_vals.append(ssim_val)

        if args.hat_dir:
            hat_name = os.path.splitext(hr_name)[0] + ".png"
            hat_path = os.path.join(args.hat_dir, hat_name)
            if os.path.exists(hat_path):
                hat_img = load_image_np(hat_path)
                hat_psnr_vals.append(compute_psnr(hat_img, hr_img))
                hat_ssim = compute_ssim(hat_img, hr_img)
                if hat_ssim is not None:
                    hat_ssim_vals.append(hat_ssim)

    print("\n" + "=" * 50)
    print("  HAT + Diffusion (YODA) Results")
    print("=" * 50)
    print(f"  PSNR  : {np.mean(psnr_vals):.4f} dB")
    if ssim_vals:
        print(f"  SSIM  : {np.mean(ssim_vals):.4f}")
    print(f"  Images: {len(sr_files)}")

    if hat_psnr_vals:
        print("\n" + "-" * 50)
        print("  HAT-only Baseline")
        print("-" * 50)
        print(f"  PSNR  : {np.mean(hat_psnr_vals):.4f} dB")
        if hat_ssim_vals:
            print(f"  SSIM  : {np.mean(hat_ssim_vals):.4f}")

    # ── LPIPS (optional) ───────────────────────────────────────────────
    file_pairs = list(zip(sr_files, hr_files))
    lpips_val = compute_lpips(args.sr_dir, args.hr_dir, file_pairs, args.device)
    if lpips_val is not None:
        print(f"\n  LPIPS : {lpips_val:.4f} (lower = better)")


    # ── FID (optional) ──────────────────────────────────────────────
    if not args.no_fid:
        fid_val = compute_fid(args.sr_dir, args.hr_dir)
        if fid_val is not None:
            print(f"\n  FID   : {fid_val:.4f} (lower = better)")

    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
